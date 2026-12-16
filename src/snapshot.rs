use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Seek};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use arrow::array::{Array, Int64Array, ListArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, UInt64Type};
use arrow::record_batch::RecordBatch;
use chrono::{Timelike, Utc};
use metriken_exposition::{Snapshot, SnapshotterBuilder};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use tempfile::NamedTempFile;
use tokio::fs::File;
use tokio::io::{AsyncWriteExt, BufWriter};
use tokio::time::{Instant, interval_at, timeout};

use crate::config::Config;
use crate::metrics::RUNNING;

/// Default maximum rows per Parquet row group.
const DEFAULT_MAX_BATCH_SIZE: usize = 50_000;

/// Captures metric snapshots at regular intervals and writes them to a parquet file
pub async fn capture_snapshots(config: Config) -> Result<()> {
    let metrics_config = match config.metrics.as_ref() {
        Some(cfg) => cfg,
        None => return Ok(()), // No metrics configured
    };

    // Parse interval
    let interval_duration = humantime::parse_duration(&metrics_config.interval)?;

    // Create a temporary file for msgpack data (will be converted to parquet)
    let temp_file = NamedTempFile::new()?;
    let file = File::from_std(temp_file.reopen()?);
    let mut writer = BufWriter::new(file);

    // Get an aligned start time (aligned to the second)
    let start = Instant::now() - Duration::from_nanos(Utc::now().nanosecond() as u64)
        + Duration::from_secs(1);

    // Create interval timer
    let mut interval = interval_at(start, interval_duration);

    // Build snapshotter with metadata
    let snapshotter = SnapshotterBuilder::new()
        .metadata("source".to_string(), env!("CARGO_PKG_NAME").to_string())
        .metadata("version".to_string(), env!("CARGO_PKG_VERSION").to_string())
        .metadata(
            "sampling_interval_ms".to_string(),
            interval_duration.as_millis().to_string(),
        )
        .build();

    log::info!(
        "Starting metrics capture to {:?} with interval {:?}",
        metrics_config.output,
        interval_duration
    );

    // Main snapshot loop
    while RUNNING.load(Ordering::Relaxed) {
        // Use timeout to check RUNNING flag periodically
        if timeout(Duration::from_secs(1), interval.tick())
            .await
            .is_err()
        {
            continue;
        }

        let snapshot = snapshotter.snapshot();

        // Serialize to msgpack using the Snapshot::to_msgpack API
        let buf = Snapshot::to_msgpack(&snapshot).expect("failed to serialize snapshot");

        // Write to temporary file
        if let Err(e) = writer.write_all(&buf).await {
            log::error!("Error writing metrics snapshot: {}", e);
            break;
        }
    }

    // Flush writer
    writer.flush().await?;
    drop(writer); // Close the writer

    // Convert msgpack to parquet
    log::info!("Converting msgpack to parquet...");

    convert_msgpack_to_parquet(
        temp_file.path(),
        &metrics_config.output,
        metrics_config.batch_size,
    )?;

    log::info!(
        "Successfully wrote metrics snapshots to {:?} (parquet format)",
        metrics_config.output
    );

    Ok(())
}

/// Converts concatenated msgpack [`Snapshot`]s into a standalone Parquet file
/// with standard (dense) histogram bucket columns, `batch_size` rows per row
/// group when given, and llm-perf's KPI template ([`crate::template`]) in the
/// file's `service_queries` metadata.
///
/// Writes standalone Parquet directly over `arrow` and `parquet` rather than
/// through `metriken_storage::convert::MsgpackToArchive`, which writes a
/// `.dendro` SQLite archive (handled by [`crate::recording`] when `[metrics]
/// output` ends in `.dendro`). Emits counters, gauges, and counting
/// histograms (the metric kinds `llm-perf` registers; `gauge_histograms` are
/// not emitted).
fn convert_msgpack_to_parquet(
    input: &Path,
    output: &Path,
    batch_size: Option<usize>,
) -> Result<i64> {
    let mut reader = BufReader::new(
        std::fs::File::open(input)
            .with_context(|| format!("opening staged snapshots at {}", input.display()))?,
    );

    let mut counters: BTreeMap<String, HashMap<String, String>> = BTreeMap::new();
    let mut gauges: BTreeMap<String, HashMap<String, String>> = BTreeMap::new();
    let mut histograms: BTreeMap<String, HashMap<String, String>> = BTreeMap::new();
    let mut file_metadata: BTreeMap<String, String> = BTreeMap::new();

    // First pass: collect the union of all metric columns and the first
    // non-empty snapshot metadata map.
    while !reader.fill_buf()?.is_empty() {
        let mut snapshot: Snapshot =
            rmp_serde::from_read(&mut reader).context("decoding staged msgpack snapshot")?;
        for counter in snapshot.counters() {
            counters.entry(counter.name).or_insert(counter.metadata);
        }
        for gauge in snapshot.gauges() {
            gauges.entry(gauge.name).or_insert(gauge.metadata);
        }
        for histogram in snapshot.histograms() {
            histograms
                .entry(histogram.name)
                .or_insert(histogram.metadata);
        }
        let snap_metadata = snapshot.metadata();
        if file_metadata.is_empty() && !snap_metadata.is_empty() {
            file_metadata.extend(snap_metadata);
        }
    }

    file_metadata.insert(
        crate::template::KEY_SERVICE_QUERIES.to_string(),
        crate::template::SERVICE_QUERIES.to_string(),
    );

    let mut fields: Vec<Field> =
        Vec::with_capacity(2 + counters.len() + gauges.len() + histograms.len());
    fields.push(
        Field::new("timestamp", DataType::UInt64, false).with_metadata(HashMap::from([
            ("metric_type".to_string(), "timestamp".to_string()),
            ("unit".to_string(), "nanoseconds".to_string()),
        ])),
    );
    fields.push(
        Field::new("duration", DataType::UInt64, true).with_metadata(HashMap::from([
            ("metric_type".to_string(), "duration".to_string()),
            ("unit".to_string(), "nanoseconds".to_string()),
        ])),
    );

    let mut counter_names = Vec::with_capacity(counters.len());
    for (name, mut metadata) in counters {
        metadata.insert("metric_type".to_string(), "counter".to_string());
        fields.push(Field::new(&name, DataType::UInt64, true).with_metadata(metadata));
        counter_names.push(name);
    }

    let mut gauge_names = Vec::with_capacity(gauges.len());
    for (name, mut metadata) in gauges {
        metadata.insert("metric_type".to_string(), "gauge".to_string());
        fields.push(Field::new(&name, DataType::Int64, true).with_metadata(metadata));
        gauge_names.push(name);
    }

    let mut histogram_names = Vec::with_capacity(histograms.len());
    for (name, mut metadata) in histograms {
        metadata.insert("metric_type".to_string(), "histogram".to_string());
        fields.push(
            Field::new(
                format!("{name}:buckets"),
                DataType::new_list(DataType::UInt64, true),
                true,
            )
            .with_metadata(metadata),
        );
        histogram_names.push(name);
    }

    let kv_metadata: Vec<KeyValue> = file_metadata
        .into_iter()
        .map(|(key, value)| KeyValue {
            key,
            value: Some(value),
        })
        .collect();

    let max_batch_size = batch_size.unwrap_or(DEFAULT_MAX_BATCH_SIZE);
    anyhow::ensure!(
        max_batch_size > 0,
        "parquet batch_size must be greater than zero"
    );

    let schema = Arc::new(Schema::new(fields));
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3)?))
        .set_key_value_metadata(Some(kv_metadata))
        .set_max_row_group_row_count(Some(max_batch_size))
        .build();

    let out_file = std::fs::File::create(output)
        .with_context(|| format!("creating parquet output at {}", output.display()))?;
    let mut writer = ArrowWriter::try_new(out_file, Arc::clone(&schema), Some(props))?;

    // Second pass: write each snapshot as one row, filling absent metrics with
    // nulls so every column stays aligned with the union schema.
    reader.rewind()?;
    while !reader.fill_buf()?.is_empty() {
        let mut snapshot: Snapshot =
            rmp_serde::from_read(&mut reader).context("decoding staged msgpack snapshot")?;

        let ts = snapshot
            .systemtime()
            .duration_since(SystemTime::UNIX_EPOCH)
            .context("snapshot timestamp predates UNIX_EPOCH")?
            .as_nanos() as u64;
        let duration = snapshot.duration().map(|d| d.as_nanos() as u64);

        let mut row_counters: HashMap<String, u64> = snapshot
            .counters()
            .into_iter()
            .map(|c| (c.name, c.value))
            .collect();
        let mut row_gauges: HashMap<String, i64> = snapshot
            .gauges()
            .into_iter()
            .map(|g| (g.name, g.value))
            .collect();
        let mut row_histograms: HashMap<String, histogram::Histogram> = snapshot
            .histograms()
            .into_iter()
            .map(|h| (h.name, h.value))
            .collect();

        let mut columns: Vec<Arc<dyn Array>> = Vec::with_capacity(schema.fields().len());
        columns.push(Arc::new(UInt64Array::from(vec![ts])));
        columns.push(Arc::new(UInt64Array::from(vec![duration])));

        for name in &counter_names {
            columns.push(Arc::new(UInt64Array::from(vec![row_counters.remove(name)])));
        }
        for name in &gauge_names {
            columns.push(Arc::new(Int64Array::from(vec![row_gauges.remove(name)])));
        }
        for name in &histogram_names {
            let list = match row_histograms.remove(name) {
                Some(hist) => ListArray::from_iter_primitive::<UInt64Type, _, _>([Some(
                    hist.as_slice()
                        .iter()
                        .map(|&count| Some(count))
                        .collect::<Vec<Option<u64>>>(),
                )]),
                None => ListArray::from_iter_primitive::<UInt64Type, Vec<Option<u64>>, _>([None]),
            };
            columns.push(Arc::new(list));
        }

        let batch = RecordBatch::try_new(Arc::clone(&schema), columns)?;
        writer.write(&batch)?;
    }

    let metadata = writer.close()?;
    Ok(metadata.file_metadata().num_rows())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Array;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use std::time::UNIX_EPOCH;

    /// The parquet written at exit carries the KPI template in its file
    /// metadata.
    #[test]
    fn parquet_carries_the_kpi_template() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("run.msgpack");
        let parquet = dir.path().join("run.parquet");
        let snapshotter = SnapshotterBuilder::new()
            .metadata("source".to_string(), env!("CARGO_PKG_NAME").to_string())
            .build();
        let mut bytes = Vec::new();
        for _ in 0..2 {
            bytes.extend(Snapshot::to_msgpack(&snapshotter.snapshot()).unwrap());
        }
        std::fs::write(&staged, bytes).unwrap();

        convert_msgpack_to_parquet(&staged, &parquet, None).unwrap();

        let file = std::fs::File::open(&parquet).unwrap();
        let reader = SerializedFileReader::new(file).expect("a parquet file");
        let kv = reader
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .cloned()
            .unwrap_or_default();
        let template = kv
            .iter()
            .find(|e| e.key == crate::template::KEY_SERVICE_QUERIES)
            .and_then(|e| e.value.as_deref());
        assert_eq!(template, Some(crate::template::SERVICE_QUERIES));
    }

    /// Round-trips msgpack snapshots with counters, gauges, histograms,
    /// sparse/dynamic metrics, snapshot metadata, and custom row-group batch
    /// sizing through `convert_msgpack_to_parquet` and verifies schema,
    /// column metadata, file metadata, compression, row groups, and cell
    /// values.
    #[test]
    fn msgpack_snapshots_round_trip_to_parquet() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("synth.msgpack");
        let out_default = dir.path().join("default.parquet");
        let out_batch1 = dir.path().join("batch1.parquet");

        let ts1 = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let ts2 = ts1 + Duration::from_secs(1);
        let ts3 = ts2 + Duration::from_secs(1);

        let h1 = histogram::Histogram::from_buckets(1, 3, vec![0, 1, 2, 0, 0, 0]).unwrap();
        let h2 = histogram::Histogram::from_buckets(1, 3, vec![0, 1, 3, 1, 0, 0]).unwrap();

        let snap_meta = HashMap::from([
            ("source".to_string(), "llm-perf".to_string()),
            ("version".to_string(), "0.1.26-alpha.1".to_string()),
            ("sampling_interval_ms".to_string(), "1000".to_string()),
        ]);

        let s1 = Snapshot::V2(metriken_model::SnapshotV2 {
            systemtime: ts1,
            duration: Duration::from_micros(500),
            metadata: snap_meta.clone(),
            counters: vec![metriken_model::Counter::new(
                "0".to_string(),
                10,
                HashMap::from([
                    ("metric".to_string(), "requests".to_string()),
                    ("status".to_string(), "sent".to_string()),
                ]),
            )],
            gauges: vec![metriken_model::Gauge::new(
                "1".to_string(),
                4,
                HashMap::from([("metric".to_string(), "requests_inflight".to_string())]),
            )],
            histograms: vec![metriken_model::Histogram::new(
                "2".to_string(),
                h1,
                HashMap::from([
                    ("metric".to_string(), "request_latency".to_string()),
                    ("unit".to_string(), "nanoseconds".to_string()),
                    ("grouping_power".to_string(), "1".to_string()),
                    ("max_value_power".to_string(), "3".to_string()),
                ]),
            )],
            gauge_histograms: vec![],
        });
        let s2 = Snapshot::V2(metriken_model::SnapshotV2 {
            systemtime: ts2,
            duration: Duration::from_micros(750),
            metadata: snap_meta.clone(),
            counters: vec![
                metriken_model::Counter::new(
                    "0".to_string(),
                    25,
                    HashMap::from([
                        ("metric".to_string(), "requests".to_string()),
                        ("status".to_string(), "sent".to_string()),
                    ]),
                ),
                metriken_model::Counter::new(
                    "3".to_string(),
                    2,
                    HashMap::from([
                        ("metric".to_string(), "requests".to_string()),
                        ("status".to_string(), "error".to_string()),
                    ]),
                ),
            ],
            gauges: vec![metriken_model::Gauge::new(
                "1".to_string(),
                -1,
                HashMap::from([("metric".to_string(), "requests_inflight".to_string())]),
            )],
            histograms: vec![],
            gauge_histograms: vec![],
        });
        let s3 = Snapshot::V2(metriken_model::SnapshotV2 {
            systemtime: ts3,
            duration: Duration::from_micros(600),
            metadata: snap_meta,
            counters: vec![metriken_model::Counter::new(
                "0".to_string(),
                40,
                HashMap::from([
                    ("metric".to_string(), "requests".to_string()),
                    ("status".to_string(), "sent".to_string()),
                ]),
            )],
            gauges: vec![],
            histograms: vec![metriken_model::Histogram::new(
                "2".to_string(),
                h2,
                HashMap::from([
                    ("metric".to_string(), "request_latency".to_string()),
                    ("unit".to_string(), "nanoseconds".to_string()),
                    ("grouping_power".to_string(), "1".to_string()),
                    ("max_value_power".to_string(), "3".to_string()),
                ]),
            )],
            gauge_histograms: vec![],
        });

        let mut bytes = Vec::new();
        for s in [&s1, &s2, &s3] {
            bytes.extend(Snapshot::to_msgpack(s).unwrap());
        }
        std::fs::write(&staged, bytes).unwrap();

        let rows = convert_msgpack_to_parquet(&staged, &out_default, None).unwrap();
        assert_eq!(rows, 3);

        let file = std::fs::File::open(&out_default).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();

        // Row groups & compression
        assert_eq!(builder.metadata().num_row_groups(), 1);
        assert_eq!(builder.metadata().row_group(0).num_rows(), 3);
        assert_eq!(
            builder.metadata().row_group(0).column(0).compression(),
            Compression::ZSTD(ZstdLevel::default())
        );

        // File-level key-value metadata
        let file_kv: HashMap<String, Option<String>> = builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|kv| (kv.key, kv.value))
            .collect();
        assert_eq!(
            file_kv.get("source").and_then(|v| v.as_deref()),
            Some("llm-perf")
        );
        assert_eq!(
            file_kv
                .get("sampling_interval_ms")
                .and_then(|v| v.as_deref()),
            Some("1000")
        );
        assert_eq!(
            file_kv
                .get(crate::template::KEY_SERVICE_QUERIES)
                .and_then(|v| v.as_deref()),
            Some(crate::template::SERVICE_QUERIES)
        );

        // Schema fields & field metadata
        let schema = builder.schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(
            names,
            vec!["timestamp", "duration", "0", "3", "1", "2:buckets"]
        );
        assert_eq!(
            schema
                .field(0)
                .metadata()
                .get("metric_type")
                .map(String::as_str),
            Some("timestamp")
        );
        assert_eq!(
            schema
                .field(1)
                .metadata()
                .get("metric_type")
                .map(String::as_str),
            Some("duration")
        );
        assert_eq!(
            schema
                .field(2)
                .metadata()
                .get("metric_type")
                .map(String::as_str),
            Some("counter")
        );
        assert_eq!(
            schema.field(2).metadata().get("status").map(String::as_str),
            Some("sent")
        );
        assert_eq!(
            schema.field(3).metadata().get("status").map(String::as_str),
            Some("error")
        );
        assert_eq!(
            schema
                .field(4)
                .metadata()
                .get("metric_type")
                .map(String::as_str),
            Some("gauge")
        );
        assert_eq!(
            schema
                .field(5)
                .metadata()
                .get("metric_type")
                .map(String::as_str),
            Some("histogram")
        );
        assert_eq!(
            schema
                .field(5)
                .metadata()
                .get("grouping_power")
                .map(String::as_str),
            Some("1")
        );

        // Row values
        let batch = builder.build().unwrap().next().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 3);

        let ts_col = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(
            ts_col.values(),
            &[
                1_700_000_000_000_000_000u64,
                1_700_000_001_000_000_000u64,
                1_700_000_002_000_000_000u64,
            ]
        );

        let dur_col = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(dur_col.values(), &[500_000u64, 750_000, 600_000]);

        let c0 = batch
            .column(2)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(
            c0.iter().collect::<Vec<_>>(),
            vec![Some(10), Some(25), Some(40)]
        );

        let c3 = batch
            .column(3)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(c3.iter().collect::<Vec<_>>(), vec![None, Some(2), None]);

        let g1 = batch
            .column(4)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(g1.iter().collect::<Vec<_>>(), vec![Some(4), Some(-1), None]);

        let h2_col = batch
            .column(5)
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap();
        assert!(!h2_col.is_null(0));
        assert!(h2_col.is_null(1));
        assert!(!h2_col.is_null(2));
        assert_eq!(
            h2_col
                .value(0)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values(),
            &[0, 1, 2, 0, 0, 0]
        );
        assert_eq!(
            h2_col
                .value(2)
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values(),
            &[0, 1, 3, 1, 0, 0]
        );

        // Custom batch_size = Some(1) produces one row group per row
        let rows_batch1 = convert_msgpack_to_parquet(&staged, &out_batch1, Some(1)).unwrap();
        assert_eq!(rows_batch1, 3);
        let builder_b1 =
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&out_batch1).unwrap())
                .unwrap();
        assert_eq!(builder_b1.metadata().num_row_groups(), 3);
        for rg in 0..3 {
            assert_eq!(builder_b1.metadata().row_group(rg).num_rows(), 1);
        }

        // batch_size = Some(0) returns an error instead of panicking inside parquet
        let out_zero = dir.path().join("zero.parquet");
        let err = convert_msgpack_to_parquet(&staged, &out_zero, Some(0)).unwrap_err();
        assert!(err.to_string().contains("batch_size"), "{err}");
        assert!(!out_zero.exists());
    }
}
