use anyhow::{Context, Result};
use arrow::array::{Array, AsArray, ListArray, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct Question {
    pub question_id: i64,
    pub question: String,
    pub options: Vec<String>,
    pub answer: String,
    pub answer_index: i64,
    pub cot_content: String,
    pub category: String,
    /// The row's `src` column: where MMLU-Pro took the question from, such as
    /// `ori_mmlu-high_school_psychology` or `stemez-Physics`. Empty when the
    /// file has no `src` column or the value is null. Used only by
    /// [`SubsetSelection::Seeded`].
    pub src: String,
}

/// Download MMLU-Pro dataset from HuggingFace and return paths to test and validation parquet files.
pub async fn download_dataset() -> Result<(PathBuf, PathBuf)> {
    let api = hf_hub::api::tokio::Api::new()?;
    let repo = api.dataset("TIGER-Lab/MMLU-Pro".to_string());

    eprintln!("Downloading MMLU-Pro dataset from HuggingFace...");

    let test_path = repo
        .get("data/test-00000-of-00001.parquet")
        .await
        .context("Failed to download test split")?;

    let val_path = repo
        .get("data/validation-00000-of-00001.parquet")
        .await
        .context("Failed to download validation split")?;

    eprintln!("Dataset cached locally.");

    Ok((test_path, val_path))
}

/// Load questions from a parquet file.
fn load_parquet(path: &PathBuf) -> Result<Vec<Question>> {
    let file = std::fs::File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut questions = Vec::new();

    for batch in reader {
        let batch = batch?;

        let question_id_col = batch
            .column_by_name("question_id")
            .context("missing question_id column")?;
        let question_col = batch
            .column_by_name("question")
            .context("missing question column")?;
        let options_col = batch
            .column_by_name("options")
            .context("missing options column")?;
        let answer_col = batch
            .column_by_name("answer")
            .context("missing answer column")?;
        let answer_index_col = batch
            .column_by_name("answer_index")
            .context("missing answer_index column")?;
        let cot_content_col = batch
            .column_by_name("cot_content")
            .context("missing cot_content column")?;
        let category_col = batch
            .column_by_name("category")
            .context("missing category column")?;
        // Optional: a file without `src` loads with every `src` empty. The
        // cast accepts any string encoding, such as a dictionary.
        let src_col = batch
            .column_by_name("src")
            .map(|c| arrow::compute::cast(c, &arrow::datatypes::DataType::Utf8))
            .transpose()
            .context("src column cannot be read as strings")?;

        let question_ids = question_id_col.as_primitive::<arrow::datatypes::Int64Type>();
        let question_strings = question_col
            .as_any()
            .downcast_ref::<StringArray>()
            .context("question column is not string")?;
        let options_list = options_col
            .as_any()
            .downcast_ref::<ListArray>()
            .context("options column is not list")?;
        let answers = answer_col
            .as_any()
            .downcast_ref::<StringArray>()
            .context("answer column is not string")?;
        let answer_indices = answer_index_col.as_primitive::<arrow::datatypes::Int64Type>();
        let cot_contents = cot_content_col
            .as_any()
            .downcast_ref::<StringArray>()
            .context("cot_content column is not string")?;
        let categories = category_col
            .as_any()
            .downcast_ref::<StringArray>()
            .context("category column is not string")?;
        let srcs = src_col
            .as_ref()
            .map(|c| {
                c.as_any()
                    .downcast_ref::<StringArray>()
                    .context("src column is not string")
            })
            .transpose()?;

        for i in 0..batch.num_rows() {
            let options_array = options_list.value(i);
            let options_strings = options_array
                .as_any()
                .downcast_ref::<StringArray>()
                .context("options values are not strings")?;

            let mut options = Vec::new();
            for j in 0..options_strings.len() {
                let opt = options_strings.value(j);
                if opt != "N/A" {
                    options.push(opt.to_string());
                }
            }

            questions.push(Question {
                question_id: question_ids.value(i),
                question: question_strings.value(i).to_string(),
                options,
                answer: answers.value(i).to_string(),
                answer_index: answer_indices.value(i),
                cot_content: cot_contents.value(i).to_string(),
                category: categories.value(i).to_string(),
                src: srcs
                    .filter(|s| s.is_valid(i))
                    .map(|s| s.value(i).to_string())
                    .unwrap_or_default(),
            });
        }
    }

    Ok(questions)
}

/// Group questions by category.
fn group_by_category(questions: Vec<Question>) -> HashMap<String, Vec<Question>> {
    let mut groups: HashMap<String, Vec<Question>> = HashMap::new();
    for q in questions {
        groups.entry(q.category.clone()).or_default().push(q);
    }
    groups
}

/// How `--subset` picks the questions of each category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubsetSelection {
    /// The first questions of each category in file order. The file is
    /// ordered by source, so this subset does not represent the category's
    /// mix of sources.
    First,
    /// A random sample with this seed, stratified by `src`. See
    /// [`select_seeded`] for the algorithm.
    Seeded(u64),
}

impl SubsetSelection {
    /// The selection rule's name, as written to `report.json` and
    /// `run_config.json`. A change to the seeded algorithm that selects other
    /// questions for some seed must get a new name.
    pub fn rule(self) -> &'static str {
        match self {
            SubsetSelection::First => "first",
            SubsetSelection::Seeded(_) => SEEDED_RULE,
        }
    }

    pub fn seed(self) -> Option<u64> {
        match self {
            SubsetSelection::First => None,
            SubsetSelection::Seeded(seed) => Some(seed),
        }
    }

    pub fn from_seed(seed: Option<u64>) -> Self {
        seed.map_or(SubsetSelection::First, SubsetSelection::Seeded)
    }
}

/// Name of the algorithm in [`select_seeded`].
pub const SEEDED_RULE: &str = "seeded-src-stratified-v1";

/// How many questions `--subset` keeps from a category of `n`:
/// `max(1, round(n * subset))`, at most `n`.
pub fn subset_size(n: usize, subset: f64) -> usize {
    ((n as f64 * subset).round() as usize).max(1).min(n)
}

/// Apply subset sampling to each category.
fn apply_subset(
    groups: HashMap<String, Vec<Question>>,
    subset: f64,
    selection: SubsetSelection,
) -> HashMap<String, Vec<Question>> {
    let mut result = HashMap::new();
    for (category, items) in groups {
        let size = subset_size(items.len(), subset);
        let selected = match selection {
            SubsetSelection::First => items.into_iter().take(size).collect(),
            SubsetSelection::Seeded(seed) => select_seeded(items, size, seed),
        };
        result.insert(category, selected);
    }
    result
}

/// The output of one SplitMix64 step from state `x` (Steele, Lea and Flood,
/// 2014): add `0x9E3779B97F4A7C15`, then mix. Written out here, not taken from
/// a crate, so a dependency upgrade cannot change which questions a seed
/// selects.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A question's place in the seeded order of its stratum.
fn sample_key(seed: u64, question_id: i64) -> u64 {
    splitmix64(splitmix64(seed) ^ question_id as u64)
}

/// The source part of `src`: the text before the first `-` (`ori_mmlu`,
/// `stemez`, `theoremQA`, ...), or all of it when it has no `-`.
fn source_of(src: &str) -> &str {
    src.split_once('-').map_or(src, |(source, _)| source)
}

/// Split `total` seats over groups of the given sizes in proportion to size,
/// by largest remainder: each group gets `floor(size * total / n)`, and the
/// seats left go one each to the groups with the largest remainder
/// `size * total mod n`, ties to the earlier group. Exact integer arithmetic.
fn largest_remainder(sizes: &[usize], total: usize) -> Vec<usize> {
    let n: usize = sizes.iter().sum();
    if n == 0 {
        return vec![0; sizes.len()];
    }
    let (t, n128) = (total as u128, n as u128);
    let mut seats: Vec<usize> = sizes
        .iter()
        .map(|&s| (s as u128 * t / n128) as usize)
        .collect();
    let left = total - seats.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    // Stable sort: equal remainders keep group order.
    order.sort_by_key(|&i| std::cmp::Reverse(sizes[i] as u128 * t % n128));
    for &i in order.iter().take(left) {
        seats[i] += 1;
    }
    seats
}

/// Choose `size` of a category's questions with `seed`, stratified by `src`.
///
/// The algorithm (rule [`SEEDED_RULE`]); changing any step changes the
/// questions a seed selects:
///
/// 1. Group the questions by source (`src` up to the first `-`), groups in
///    byte order of the source name. Split `size` over the sources by largest
///    remainder: each gets `floor(count * size / total)`, and the questions
///    left go one each to the largest remainders `count * size mod total`,
///    ties to the group that sorts first.
/// 2. Within each source, group by the full `src`, in byte order, and split
///    the source's count over those strata the same way.
/// 3. Within each stratum, order the questions by
///    `splitmix64(splitmix64(seed) ^ question_id)`, then by question id, and
///    take the stratum's count from the front. `splitmix64(x)` is the output
///    of one SplitMix64 step from state `x`: add `0x9E3779B97F4A7C15`, then
///    mix. `question_id` is taken as a two's-complement `u64`.
/// 4. Return the selected questions sorted by question id.
///
/// No step depends on the order of the input, on `HashMap` iteration or on a
/// dependency. Questions with an empty `src` form one stratum. With `size`
/// equal to the category size every question is selected.
pub fn select_seeded(items: Vec<Question>, size: usize, seed: u64) -> Vec<Question> {
    use std::collections::BTreeMap;

    let total = items.len();
    let size = size.min(total);
    let mut by_source: BTreeMap<String, BTreeMap<String, Vec<Question>>> = BTreeMap::new();
    for q in items {
        by_source
            .entry(source_of(&q.src).to_string())
            .or_default()
            .entry(q.src.clone())
            .or_default()
            .push(q);
    }

    let source_sizes: Vec<usize> = by_source
        .values()
        .map(|strata| strata.values().map(Vec::len).sum())
        .collect();
    let source_seats = largest_remainder(&source_sizes, size);

    let mut selected = Vec::with_capacity(size);
    for (strata, seats) in by_source.into_values().zip(source_seats) {
        let stratum_sizes: Vec<usize> = strata.values().map(Vec::len).collect();
        let stratum_seats = largest_remainder(&stratum_sizes, seats);
        for (mut stratum, k) in strata.into_values().zip(stratum_seats) {
            stratum.sort_by_key(|q| (sample_key(seed, q.question_id), q.question_id));
            stratum.truncate(k);
            selected.extend(stratum);
        }
    }
    selected.sort_by_key(|q| q.question_id);
    selected
}

/// Load and preprocess the MMLU-Pro dataset.
/// Returns (test_data_by_category, validation_data_by_category).
pub async fn load_mmlu_pro(
    subset: f64,
    selection: SubsetSelection,
) -> Result<(
    HashMap<String, Vec<Question>>,
    HashMap<String, Vec<Question>>,
)> {
    let (test_path, val_path) = download_dataset().await?;

    let test_questions = load_parquet(&test_path)?;
    let val_questions = load_parquet(&val_path)?;

    if selection.seed().is_some() && test_questions.iter().all(|q| q.src.is_empty()) {
        eprintln!(
            "Warning: no question in the dataset has a `src`, so the seeded subset is \
             not stratified by source."
        );
    }

    let test_grouped = group_by_category(test_questions);
    let val_grouped = group_by_category(val_questions);

    let test_data = apply_subset(test_grouped, subset, selection);

    Ok((test_data, val_grouped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, ListBuilder, RecordBatch, StringBuilder};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, GzipLevel, ZstdLevel};
    use parquet::file::properties::WriterProperties;
    use std::sync::Arc;

    /// A one-row file in the MMLU-Pro schema, written with `compression`.
    fn write_question(compression: Compression) -> tempfile::NamedTempFile {
        let mut options = ListBuilder::new(StringBuilder::new());
        options.values().append_value("4");
        options.values().append_value("N/A");
        options.values().append_value("5");
        options.append(true);
        let strings = |v: &str| Arc::new(StringArray::from(vec![v]));
        let batch = RecordBatch::try_from_iter([
            ("question_id", Arc::new(Int64Array::from(vec![7])) as _),
            ("question", strings("2 + 2?") as _),
            ("options", Arc::new(options.finish()) as _),
            ("answer", strings("A") as _),
            ("answer_index", Arc::new(Int64Array::from(vec![0])) as _),
            ("cot_content", strings("") as _),
            ("category", strings("math") as _),
        ])
        .unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let props = WriterProperties::builder()
            .set_compression(compression)
            .build();
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        file
    }

    /// parquet decodes a codec only when its feature is enabled. MMLU-Pro's
    /// files are snappy-compressed.
    #[test]
    fn load_parquet_reads_compressed_files() {
        for compression in [
            Compression::SNAPPY,
            Compression::GZIP(GzipLevel::default()),
            Compression::ZSTD(ZstdLevel::default()),
            Compression::LZ4_RAW,
        ] {
            let file = write_question(compression);
            let questions = load_parquet(&file.path().to_path_buf())
                .unwrap_or_else(|e| panic!("{compression:?}: {e}"));
            assert_eq!(questions.len(), 1);
            let q = &questions[0];
            assert_eq!(q.question_id, 7);
            assert_eq!(q.options, ["4", "5"]);
            assert_eq!(q.category, "math");
        }
    }

    /// Write `rows` as an MMLU-Pro test file. `src: None` writes a null;
    /// `with_src: false` leaves out the `src` column.
    fn write_rows(rows: &[(i64, &str, Option<&str>)], with_src: bool) -> tempfile::NamedTempFile {
        let mut options = ListBuilder::new(StringBuilder::new());
        for _ in rows {
            options.values().append_value("yes");
            options.values().append_value("no");
            options.append(true);
        }
        let n = rows.len();
        let text = |v: &str| Arc::new(StringArray::from(vec![v; n]));
        let mut columns = vec![
            (
                "question_id",
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|r| r.0))) as _,
            ),
            ("question", text("Q?") as _),
            ("options", Arc::new(options.finish()) as _),
            ("answer", text("A") as _),
            ("answer_index", Arc::new(Int64Array::from(vec![0; n])) as _),
            ("cot_content", text("") as _),
            (
                "category",
                Arc::new(StringArray::from_iter_values(rows.iter().map(|r| r.1))) as _,
            ),
        ];
        if with_src {
            columns.push((
                "src",
                Arc::new(StringArray::from_iter(rows.iter().map(|r| r.2))) as _,
            ));
        }
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        file
    }

    /// Strata of a synthetic category in the shape of MMLU-Pro's psychology:
    /// mostly original MMLU, in file order by source, with small other
    /// sources. (src, count).
    const PSYCHOLOGY: &[(&str, usize)] = &[
        ("ori_mmlu-high_school_psychology", 290),
        ("ori_mmlu-professional_psychology", 203),
        ("stemez-Psychology", 280),
        ("theoremQA-Psychology", 13),
        ("scibench-psych", 12),
    ];
    const MATH: &[(&str, usize)] = &[
        ("ori_mmlu-high_school_mathematics", 420),
        ("ori_mmlu-college_mathematics", 426),
        ("theoremQA-Math", 300),
        ("stemez-Math", 150),
        ("scibench-calc", 55),
    ];

    /// Rows of both categories in file order (grouped by source), with
    /// question ids that are not in row order.
    fn rows() -> Vec<(i64, &'static str, Option<&'static str>)> {
        let mut rows = Vec::new();
        let mut i = 0i64;
        for (category, strata) in [("psychology", PSYCHOLOGY), ("math", MATH)] {
            for &(src, count) in strata {
                for _ in 0..count {
                    // A permutation of 0..2149 (7919 is prime and does not divide it).
                    rows.push(((i * 7919) % 2149 + 1000, category, Some(src)));
                    i += 1;
                }
            }
        }
        assert_eq!(rows.len(), 2149);
        rows
    }

    fn load_rows(rows: &[(i64, &str, Option<&str>)]) -> HashMap<String, Vec<Question>> {
        group_by_category(load_parquet(&write_rows(rows, true).path().to_path_buf()).unwrap())
    }

    fn ids(questions: &[Question]) -> Vec<i64> {
        questions.iter().map(|q| q.question_id).collect()
    }

    #[test]
    fn splitmix64_matches_reference_output() {
        // The first two outputs of the reference SplitMix64 seeded with 0.
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(0x9E37_79B9_7F4A_7C15), 0x6E78_9E6A_A1B9_65F4);
    }

    #[test]
    fn largest_remainder_splits_exactly_with_ties_to_the_earlier_group() {
        assert_eq!(largest_remainder(&[1, 1, 1], 2), [1, 1, 0]);
        assert_eq!(largest_remainder(&[5, 3, 2], 5), [3, 1, 1]);
        assert_eq!(largest_remainder(&[10, 0], 10), [10, 0]);
        assert_eq!(largest_remainder(&[], 0), Vec::<usize>::new());
    }

    #[test]
    fn src_is_read_and_empty_when_null_or_missing() {
        let rows = [(1, "math", Some("stemez-Math")), (2, "math", None)];
        let with = load_parquet(&write_rows(&rows, true).path().to_path_buf()).unwrap();
        assert_eq!(with[0].src, "stemez-Math");
        assert_eq!(with[1].src, "");
        let without = load_parquet(&write_rows(&rows, false).path().to_path_buf()).unwrap();
        assert!(without.iter().all(|q| q.src.is_empty()));
    }

    #[test]
    fn src_is_read_from_a_dictionary_column() {
        let file = write_rows(&[(1, "math", None), (2, "math", None)], false);
        let reader = ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.into_iter().next().unwrap().unwrap();
        let src: arrow::array::DictionaryArray<arrow::datatypes::Int32Type> =
            vec![Some("stemez-Math"), None].into_iter().collect();
        let mut columns: Vec<(String, arrow::array::ArrayRef)> = batch
            .schema()
            .fields()
            .iter()
            .zip(batch.columns())
            .map(|(f, c)| (f.name().clone(), c.clone()))
            .collect();
        columns.push(("src".to_string(), Arc::new(src)));
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let out = tempfile::NamedTempFile::new().unwrap();
        let mut writer = ArrowWriter::try_new(out.reopen().unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        let questions = load_parquet(&out.path().to_path_buf()).unwrap();
        assert_eq!(questions[0].src, "stemez-Math");
        assert_eq!(questions[1].src, "");
    }

    /// The questions seed 42 selects at 0.05 are pinned: a change to the
    /// algorithm, the platform or a dependency that selects others fails
    /// here. Reordering the file's rows changes nothing.
    #[test]
    fn seed_selects_pinned_questions_whatever_the_row_order() {
        let mut rows = rows();
        let expected_psychology: Vec<i64> = vec![
            1067, 1093, 1098, 1234, 1285, 1340, 1352, 1416, 1514, 1601, 1689, 1701, 1762, 1787,
            1806, 1862, 1912, 1950, 1955, 1956, 2031, 2043, 2104, 2198, 2223, 2254, 2371, 2557,
            2608, 2688, 2720, 2781, 2918, 2948, 2998, 2999, 3018, 3030, 3043, 3086,
        ];
        let expected_math: Vec<i64> = vec![
            1059, 1126, 1225, 1280, 1313, 1362, 1401, 1413, 1506, 1512, 1518, 1522, 1592, 1625,
            1628, 1642, 1659, 1693, 1734, 1748, 1777, 1791, 1871, 1935, 1938, 1971, 2014, 2072,
            2108, 2112, 2158, 2189, 2311, 2336, 2337, 2394, 2407, 2482, 2511, 2513, 2523, 2559,
            2575, 2617, 2647, 2654, 2684, 2711, 2727, 2728, 2749, 2754, 2760, 2804, 2851, 2889,
            2940, 2945, 2964, 2976, 2978, 2985, 2989, 2990, 3025, 3038, 3077, 3081,
        ];
        for order in 0..3 {
            match order {
                1 => rows.reverse(),
                2 => rows.sort_by_key(|r| (r.0 * 31) % 977),
                _ => {}
            }
            let subset = apply_subset(load_rows(&rows), 0.05, SubsetSelection::Seeded(42));
            assert_eq!(
                ids(&subset["psychology"]),
                expected_psychology,
                "order {order}"
            );
            assert_eq!(ids(&subset["math"]), expected_math, "order {order}");
        }
        let other = apply_subset(load_rows(&rows), 0.05, SubsetSelection::Seeded(43));
        assert_ne!(ids(&other["psychology"]), expected_psychology);
    }

    #[test]
    fn seeded_subset_keeps_category_sizes_and_source_mix() {
        let data = load_rows(&rows());
        for subset in [0.01, 0.05, 0.1, 0.37] {
            let first = apply_subset(data.clone(), subset, SubsetSelection::First);
            for seed in [0, 1, 42, u64::MAX] {
                let seeded = apply_subset(data.clone(), subset, SubsetSelection::Seeded(seed));
                for (category, full) in &data {
                    let picked = &seeded[category];
                    // Same size as the unseeded subset.
                    assert_eq!(picked.len(), first[category].len());
                    assert_eq!(picked.len(), subset_size(full.len(), subset));
                    let mut seen = std::collections::HashSet::new();
                    assert!(picked.iter().all(|q| seen.insert(q.question_id)));
                    // Each source within one question of its share.
                    let count = |qs: &[Question], source: &str| {
                        qs.iter().filter(|q| source_of(&q.src) == source).count() as f64
                    };
                    for source in ["ori_mmlu", "stemez", "theoremQA", "scibench"] {
                        let share = count(full, source) / full.len() as f64;
                        let expected = share * picked.len() as f64;
                        let got = count(picked, source);
                        assert!(
                            (got - expected).abs() < 1.0,
                            "{category} {subset} {seed} {source}: {got} vs {expected}"
                        );
                    }
                }
            }
        }
        // Unseeded, every psychology question at 0.05 is original MMLU.
        let first = apply_subset(data, 0.05, SubsetSelection::First);
        assert!(
            first["psychology"]
                .iter()
                .all(|q| q.src.starts_with("ori_mmlu"))
        );
    }

    #[test]
    fn unseeded_subset_is_the_first_rows_in_file_order() {
        let rows = rows();
        let data = load_rows(&rows);
        let first = apply_subset(data, 0.05, SubsetSelection::First);
        let expected: Vec<i64> = rows
            .iter()
            .filter(|r| r.1 == "psychology")
            .take(40)
            .map(|r| r.0)
            .collect();
        assert_eq!(ids(&first["psychology"]), expected);
    }

    #[test]
    fn seeded_full_subset_selects_every_question() {
        let data = load_rows(&rows());
        let all = apply_subset(data.clone(), 1.0, SubsetSelection::Seeded(7));
        for (category, full) in &data {
            let mut want = ids(full);
            want.sort();
            assert_eq!(ids(&all[category]), want);
        }
    }

    #[test]
    fn seeded_subset_without_src_is_one_stratum() {
        let questions: Vec<Question> = load_parquet(
            &write_rows(
                &[(3, "law", None), (1, "law", None), (2, "law", None)],
                false,
            )
            .path()
            .to_path_buf(),
        )
        .unwrap();
        let picked = select_seeded(questions, 2, 5);
        assert_eq!(picked.len(), 2);
        assert!(
            picked
                .windows(2)
                .all(|w| w[0].question_id < w[1].question_id)
        );
    }
}
