//! `llm-perf kl-divergence --format json` run as a process on the captures in
//! `tests/fixtures/kl-divergence/` (see its README): agreement with 0.1.22's
//! reports, run-to-run byte identity and agreement with the golden reports,
//! and the `per_prompt` contract slipway reads.

use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kl-divergence")
}

/// The JSON report text for the `mode` baseline and candidate captures.
fn report(mode: &str) -> String {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("report.json");
    let f = fixtures();
    let status = Command::new(env!("CARGO_BIN_EXE_llm-perf"))
        .arg("kl-divergence")
        .arg(f.join(format!("{mode}-baseline.jsonl")))
        .arg(f.join(format!("{mode}-candidate.jsonl")))
        .args(["--format", "json", "--output"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(status.status.success(), "{status:?}");
    std::fs::read_to_string(&out).unwrap()
}

fn golden(name: &str) -> String {
    std::fs::read_to_string(fixtures().join(name)).unwrap()
}

/// Compare `new` with `old` and return every difference: a number differing
/// by more than 1e-9 relative plus 1e-15 absolute, any other value that is
/// not equal, and any key present on one side only.
fn diff(path: &str, old: &serde_json::Value, new: &serde_json::Value, out: &mut Vec<String>) {
    use serde_json::Value;
    match (old, new) {
        (Value::Object(o), Value::Object(n)) => {
            for (k, ov) in o {
                match n.get(k) {
                    Some(nv) => diff(&format!("{path}.{k}"), ov, nv, out),
                    None => out.push(format!("{path}.{k}: missing from the new report")),
                }
            }
            for k in n.keys().filter(|k| !o.contains_key(*k)) {
                out.push(format!("{path}.{k}: not in the 0.1.22 report"));
            }
        }
        (Value::Array(o), Value::Array(n)) => {
            if o.len() != n.len() {
                out.push(format!("{path}: length {} vs {}", o.len(), n.len()));
            }
            for (i, (ov, nv)) in o.iter().zip(n).enumerate() {
                diff(&format!("{path}[{i}]"), ov, nv, out);
            }
        }
        (Value::Number(o), Value::Number(n)) if o.is_f64() || n.is_f64() => {
            let (o, n) = (o.as_f64().unwrap(), n.as_f64().unwrap());
            if (o - n).abs() > 1e-9 * o.abs().max(n.abs()) + 1e-15 {
                out.push(format!("{path}: {o:e} vs {n:e}"));
            }
        }
        _ if old != new => out.push(format!("{path}: {old} vs {new}")),
        _ => {}
    }
}

#[test]
fn chat_and_raw_reports_agree_with_0_1_22() {
    for mode in ["chat", "raw"] {
        let old: serde_json::Value =
            serde_json::from_str(&golden(&format!("golden-0.1.22-{mode}.json"))).unwrap();
        let mut new: serde_json::Value = serde_json::from_str(&report(mode)).unwrap();
        // The one key added since 0.1.22.
        assert!(new["censored_mass_mean"].is_f64(), "{mode}: {new}");
        new.as_object_mut().unwrap().remove("censored_mass_mean");
        let mut diffs = Vec::new();
        diff(mode, &old, &new, &mut diffs);
        assert!(diffs.is_empty(), "{mode}: {diffs:#?}");
    }
}

#[test]
fn reports_are_byte_identical_across_runs_and_match_the_golden_files() {
    // Each run is a new process with new HashMap seeds; the sums iterate in
    // slice order, so the bytes do not depend on them and three runs on one
    // machine are byte-identical. Across platforms they are not: `f64::ln`
    // and `exp` call the platform libm, and macOS and glibc differ in the
    // last bits. The golden files (written on macOS arm64) are therefore
    // compared with the same tolerance as the 0.1.22 comparison.
    for mode in ["chat", "raw", "forced"] {
        let first = report(mode);
        for run in 1..3 {
            assert_eq!(report(mode), first, "{mode}, run {run}");
        }
        let want: serde_json::Value =
            serde_json::from_str(&golden(&format!("golden-{mode}.json"))).unwrap();
        let got: serde_json::Value = serde_json::from_str(&first).unwrap();
        let mut diffs = Vec::new();
        diff(mode, &want, &got, &mut diffs);
        assert!(diffs.is_empty(), "{mode}: {diffs:#?}");
    }
}

/// Decision E of slipway's teacher-forced KL plan: slipway's adapter reads
/// `per_prompt[].prompt_index` and `per_prompt[].mean_kl` from every mode's
/// JSON report to compute intervals.
#[test]
fn json_reports_carry_per_prompt_in_every_mode() {
    for mode in ["chat", "raw", "forced"] {
        let r: serde_json::Value = serde_json::from_str(&report(mode)).unwrap();
        let per_prompt = r["per_prompt"]
            .as_array()
            .unwrap_or_else(|| panic!("{mode}: no per_prompt in {r}"));
        assert_eq!(
            per_prompt.len() as u64,
            r["num_prompts_compared"].as_u64().unwrap(),
            "{mode}"
        );
        assert!(!per_prompt.is_empty(), "{mode}");
        for p in per_prompt {
            assert!(p["prompt_index"].is_u64(), "{mode}: {p}");
            assert!(p["mean_kl"].is_f64(), "{mode}: {p}");
        }
    }
}

#[test]
fn forced_report_names_c_k_and_top_n() {
    let r: serde_json::Value = serde_json::from_str(&report("forced")).unwrap();
    assert_eq!(r["mode"], "forced");
    assert_eq!(r["context_tokens"], 21);
    assert_eq!(r["scored_tokens"], 8);
    assert_eq!(r["top_n"], 20);
    assert_eq!(r["num_positions_compared"], 16);
    for mode in ["chat", "raw"] {
        let r: serde_json::Value = serde_json::from_str(&report(mode)).unwrap();
        for k in ["context_tokens", "scored_tokens", "top_n"] {
            assert!(r.get(k).is_none(), "{mode} report has {k}");
        }
    }
}
