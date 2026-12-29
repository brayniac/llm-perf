use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use super::config::Config;
use super::evaluate::{CategoryStats, TokenStats};

/// Canonical MMLU-Pro category order, matching the parser in llm-performance.
/// Categories not in this list are appended alphabetically at the end.
const CANONICAL_CATEGORY_ORDER: &[&str] = &[
    "biology",
    "business",
    "chemistry",
    "computer science",
    "economics",
    "engineering",
    "health",
    "history",
    "law",
    "math",
    "philosophy",
    "physics",
    "psychology",
    "other",
];

/// Order categories to match the canonical MMLU-Pro order expected by llm-performance.
fn order_categories(stats: &HashMap<String, CategoryStats>) -> Vec<String> {
    let mut ordered = Vec::new();

    // Add categories in canonical order if they exist in stats
    for &cat in CANONICAL_CATEGORY_ORDER {
        if stats.contains_key(cat) {
            ordered.push(cat.to_string());
        }
    }

    // Append any extra categories not in the canonical list, sorted alphabetically
    let mut extra: Vec<String> = stats
        .keys()
        .filter(|k| !CANONICAL_CATEGORY_ORDER.contains(&k.as_str()))
        .cloned()
        .collect();
    extra.sort();
    ordered.extend(extra);

    ordered
}

/// Generate and save the final report (both text and JSON).
pub fn generate_report(
    config: &Config,
    model: &str,
    stats: &HashMap<String, CategoryStats>,
    token_stats: &TokenStats,
    elapsed: Duration,
    output_dir: &Path,
) {
    generate_text_report(config, model, stats, token_stats, elapsed, output_dir);
    generate_json_report(config, model, stats, token_stats, elapsed, output_dir);
}

fn generate_text_report(
    config: &Config,
    model: &str,
    stats: &HashMap<String, CategoryStats>,
    token_stats: &TokenStats,
    elapsed: Duration,
    output_dir: &Path,
) {
    let report_path = output_dir.join("report.txt");
    let mut lines: Vec<String> = Vec::new();

    // Timestamp
    lines.push(format!("{}", chrono::Local::now()));

    // Config (without api_key)
    lines.push(format!("Model: {}", model));
    lines.push(format!("URL: {}", config.endpoint.base_url));
    lines.push(format!("Temperature: {}", config.inference.temperature));
    lines.push(format!("Top P: {}", config.inference.top_p));
    lines.push(format!("Max Tokens: {}", config.inference.max_tokens));
    lines.push(format!(
        "Concurrent Requests: {}",
        config.load.concurrent_requests
    ));
    lines.push(format!("Subset: {}", config.load.subset));
    if let Some(seed) = config.load.subset_seed {
        lines.push(format!(
            "Subset Selection: {} (seed {seed})",
            config.load.subset_selection().rule()
        ));
    }
    lines.push(format!("Mode: {}", config.inference.mode));
    lines.push(format!("Shots: {}", config.inference.num_shots));
    match config.inference.max_context_tokens {
        Some(ctx) => lines.push(format!("Max Context Tokens: {}", ctx)),
        None => lines.push("Max Context Tokens: unset".to_string()),
    }
    if !config.comment.is_empty() {
        lines.push(format!("Comment: {}", config.comment));
    }
    lines.push(String::new());

    // Per-category results
    let mut total_corr = 0u32;
    let mut total_wrong = 0u32;
    let mut total_extraction_failures = 0u32;
    let mut total_errors = 0u32;
    let mut total_skipped = 0u32;
    let mut total_truncated = 0u32;
    let mut total_truncated_correct = 0u32;
    let mut total_no_answer = 0u32;
    let categories = order_categories(stats);

    for category in &categories {
        if let Some(s) = stats.get(category) {
            let total = s.total();
            let acc = if total > 0 {
                s.correct as f64 / total as f64 * 100.0
            } else {
                0.0
            };
            let mut detail = format!(
                "{}: {}/{} ({:.2}%), {} extraction failures",
                category, s.correct, total, acc, s.extraction_failures
            );
            if s.truncated > 0 {
                detail.push_str(&format!(", {} truncated", s.truncated));
            }
            if s.no_answer > 0 {
                detail.push_str(&format!(", {} no answer", s.no_answer));
            }
            if s.errors > 0 {
                detail.push_str(&format!(", {} errors", s.errors));
            }
            if s.skipped > 0 {
                detail.push_str(&format!(", {} skipped", s.skipped));
            }
            lines.push(detail);
            total_corr += s.correct;
            total_wrong += s.wrong;
            total_extraction_failures += s.extraction_failures;
            total_errors += s.errors;
            total_skipped += s.skipped;
            total_truncated += s.truncated;
            total_truncated_correct += s.truncated_correct;
            total_no_answer += s.no_answer;
        }
    }

    lines.push(String::new());

    // Total
    let total = total_corr + total_wrong + total_errors + total_skipped;
    let acc = if total > 0 {
        total_corr as f64 / total as f64 * 100.0
    } else {
        0.0
    };
    let total_non_truncated = (total_corr + total_wrong).saturating_sub(total_truncated);
    let total_non_truncated_corr = total_corr.saturating_sub(total_truncated_correct);
    lines.push(format!("Total: {}/{}, {:.2}%", total_corr, total, acc));
    lines.push(format!(
        "Extraction failures: {} (counted as wrong)",
        total_extraction_failures
    ));
    lines.push(format!(
        "Truncated (finish_reason=length): {}",
        total_truncated
    ));
    lines.push(format!("No answer text: {}", total_no_answer));
    match non_truncated_accuracy(
        total_corr,
        total_wrong,
        total_truncated,
        total_truncated_correct,
    ) {
        Some(nt_acc) => lines.push(format!(
            "Non-truncated accuracy: {}/{}, {:.2}%",
            total_non_truncated_corr, total_non_truncated, nt_acc
        )),
        None => lines.push("Non-truncated accuracy: n/a (0 non-truncated replies)".to_string()),
    }
    if total_errors > 0 {
        lines.push(format!("Request errors: {}", total_errors));
    }
    lines.push(format!(
        "Skipped (prompt too long at 0 shots, counted as wrong): {}",
        total_skipped
    ));
    let shots = shots_distribution(stats);
    lines.push(format!(
        "Shots used (shots: questions): {}",
        if shots.is_empty() {
            "none recorded".to_string()
        } else {
            shots
                .iter()
                .rev()
                .map(|(k, n)| format!("{}: {}", k, n))
                .collect::<Vec<_>>()
                .join(", ")
        }
    ));
    lines.push(String::new());

    // Markdown table
    let mut header_names = vec!["overall".to_string()];
    header_names.extend(categories.iter().cloned());
    let header = format!("| {} |", header_names.join(" | "));
    let separator = format!(
        "| {} |",
        header_names
            .iter()
            .map(|name| "-".repeat(name.len()))
            .collect::<Vec<_>>()
            .join(" | ")
    );

    let mut scores = Vec::new();
    // Overall score first
    scores.push(format!("{:.2}", acc));
    for category in &categories {
        if let Some(s) = stats.get(category) {
            let cat_total = s.total();
            let cat_acc = if cat_total > 0 {
                s.correct as f64 / cat_total as f64 * 100.0
            } else {
                0.0
            };
            scores.push(format!("{:.2}", cat_acc));
        }
    }
    let score_row = format!("| {} |", scores.join(" | "));

    lines.push("Markdown Table:".to_string());
    lines.push(header);
    lines.push(separator);
    lines.push(score_row);
    lines.push(String::new());

    // Token usage
    if !token_stats.prompt_tokens.is_empty() && !token_stats.completion_tokens.is_empty() {
        let duration_secs = elapsed.as_secs_f64();

        let ptoks: Vec<f64> = token_stats
            .prompt_tokens
            .iter()
            .map(|&t| t as f64)
            .collect();
        let ctoks: Vec<f64> = token_stats
            .completion_tokens
            .iter()
            .map(|&t| t as f64)
            .collect();

        let p_min = ptoks.iter().cloned().fold(f64::INFINITY, f64::min);
        let p_max = ptoks.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p_sum: f64 = ptoks.iter().sum();
        let p_avg = p_sum / ptoks.len() as f64;

        let c_min = ctoks.iter().cloned().fold(f64::INFINITY, f64::min);
        let c_max = ctoks.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let c_sum: f64 = ctoks.iter().sum();
        let c_avg = c_sum / ctoks.len() as f64;
        let mut sorted_ctoks = token_stats.completion_tokens.clone();
        sorted_ctoks.sort_unstable();
        let c_p50 = percentile_u32(&sorted_ctoks, 50.0);
        let c_p95 = percentile_u32(&sorted_ctoks, 95.0);

        lines.push("Token Usage:".to_string());
        lines.push(format!(
            "Prompt tokens: min {:.0}, average {:.0}, max {:.0}, total {:.0}, tk/s {:.2}",
            p_min,
            p_avg,
            p_max,
            p_sum,
            p_sum / duration_secs
        ));
        lines.push(format!(
            "Completion tokens: min {:.0}, average {:.0}, max {:.0}, total {:.0}, tk/s {:.2}",
            c_min,
            c_avg,
            c_max,
            c_sum,
            c_sum / duration_secs
        ));
        lines.push(format!(
            "Completion token quantiles: p50 {}, p95 {}",
            c_p50, c_p95
        ));
        lines.push(String::new());
    }

    // Elapsed time
    lines.push(format!(
        "Finished the benchmark in {}.",
        format_duration(elapsed)
    ));

    // Print to stdout
    for line in &lines {
        println!("{}", line);
    }

    // Write to file
    if let Ok(mut file) = std::fs::File::create(&report_path) {
        for line in &lines {
            let _ = writeln!(file, "{}", line);
        }
        eprintln!("Report saved to: {}", report_path.display());
    }
}

fn generate_json_report(
    config: &Config,
    model: &str,
    stats: &HashMap<String, CategoryStats>,
    token_stats: &TokenStats,
    elapsed: Duration,
    output_dir: &Path,
) {
    let report_path = output_dir.join("report.json");
    let categories = order_categories(stats);

    let mut total_correct = 0u32;
    let mut total_wrong = 0u32;
    let mut total_extraction_failures = 0u32;
    let mut total_errors = 0u32;
    let mut total_skipped = 0u32;
    let mut total_truncated = 0u32;
    let mut total_truncated_correct = 0u32;
    let mut total_no_answer = 0u32;

    let mut category_results = serde_json::Map::new();
    for category in &categories {
        if let Some(s) = stats.get(category) {
            let total = s.total();
            let acc = if total > 0 {
                s.correct as f64 / total as f64 * 100.0
            } else {
                0.0
            };
            category_results.insert(
                category.clone(),
                serde_json::json!({
                    "correct": s.correct,
                    "wrong": s.wrong,
                    "errors": s.errors,
                    "skipped": s.skipped,
                    "total": total,
                    "accuracy": round2(acc),
                    "extraction_failures": s.extraction_failures,
                    "truncated": s.truncated,
                    "no_answer": s.no_answer,
                    "non_truncated_accuracy": s.non_truncated_accuracy().map(round2),
                }),
            );
            total_correct += s.correct;
            total_wrong += s.wrong;
            total_extraction_failures += s.extraction_failures;
            total_errors += s.errors;
            total_skipped += s.skipped;
            total_truncated += s.truncated;
            total_truncated_correct += s.truncated_correct;
            total_no_answer += s.no_answer;
        }
    }

    let total = total_correct + total_wrong + total_errors + total_skipped;
    let overall_acc = if total > 0 {
        total_correct as f64 / total as f64 * 100.0
    } else {
        0.0
    };
    let overall_non_truncated_acc = non_truncated_accuracy(
        total_correct,
        total_wrong,
        total_truncated,
        total_truncated_correct,
    )
    .map(round2);

    let mut report = serde_json::json!({
        "timestamp": chrono::Local::now().to_rfc3339(),
        "config": {
            "model": model,
            "base_url": config.endpoint.base_url,
            "temperature": config.inference.temperature,
            "top_p": config.inference.top_p,
            "max_tokens": config.inference.max_tokens,
            "concurrent_requests": config.load.concurrent_requests,
            "subset": config.load.subset,
            "mode": config.inference.mode.as_str(),
            "num_shots": config.inference.num_shots,
            "max_context_tokens": config.inference.max_context_tokens,
        },
        "overall": {
            "correct": total_correct,
            "wrong": total_wrong,
            "errors": total_errors,
            "skipped": total_skipped,
            "total": total,
            "accuracy": round2(overall_acc),
            "extraction_failures": total_extraction_failures,
            "truncated": total_truncated,
            "no_answer": total_no_answer,
            "non_truncated_accuracy": overall_non_truncated_acc,
        },
        "shots_used": shots_distribution(stats)
            .into_iter()
            .map(|(k, n)| (k.to_string(), serde_json::json!(n)))
            .collect::<serde_json::Map<_, _>>(),
        "categories": category_results,
        "elapsed_seconds": round2(elapsed.as_secs_f64()),
    });

    // Only seeded runs add these, so an unseeded report is unchanged.
    if let Some(seed) = config.load.subset_seed {
        report["config"]["subset_selection"] =
            serde_json::json!(config.load.subset_selection().rule());
        report["config"]["subset_seed"] = serde_json::json!(seed);
    }

    if !config.comment.is_empty() {
        report["config"]["comment"] = serde_json::json!(config.comment);
    }

    // Token usage
    if !token_stats.prompt_tokens.is_empty() && !token_stats.completion_tokens.is_empty() {
        let duration_secs = elapsed.as_secs_f64();

        let ptoks: Vec<f64> = token_stats
            .prompt_tokens
            .iter()
            .map(|&t| t as f64)
            .collect();
        let ctoks: Vec<f64> = token_stats
            .completion_tokens
            .iter()
            .map(|&t| t as f64)
            .collect();

        let p_sum: f64 = ptoks.iter().sum();
        let c_sum: f64 = ctoks.iter().sum();
        let mut sorted_ctoks = token_stats.completion_tokens.clone();
        sorted_ctoks.sort_unstable();

        report["tokens"] = serde_json::json!({
            "prompt": {
                "min": ptoks.iter().cloned().fold(f64::INFINITY, f64::min) as u64,
                "max": ptoks.iter().cloned().fold(f64::NEG_INFINITY, f64::max) as u64,
                "average": round2(p_sum / ptoks.len() as f64),
                "total": p_sum as u64,
                "tokens_per_second": round2(p_sum / duration_secs),
            },
            "completion": {
                "min": ctoks.iter().cloned().fold(f64::INFINITY, f64::min) as u64,
                "max": ctoks.iter().cloned().fold(f64::NEG_INFINITY, f64::max) as u64,
                "average": round2(c_sum / ctoks.len() as f64),
                "p50": percentile_u32(&sorted_ctoks, 50.0),
                "p95": percentile_u32(&sorted_ctoks, 95.0),
                "total": c_sum as u64,
                "tokens_per_second": round2(c_sum / duration_secs),
            },
        });
    }

    match serde_json::to_string_pretty(&report) {
        Ok(json) => {
            if let Err(e) = std::fs::write(&report_path, &json) {
                eprintln!("Failed to write JSON report: {}", e);
            } else {
                eprintln!("JSON report saved to: {}", report_path.display());
            }
        }
        Err(e) => eprintln!("Failed to serialize JSON report: {}", e),
    }
}

/// Number of questions that received a response, by shot count, summed over
/// categories.
/// Skipped questions and request errors are not included.
fn shots_distribution(stats: &HashMap<String, CategoryStats>) -> BTreeMap<usize, u32> {
    let mut dist = BTreeMap::new();
    for s in stats.values() {
        for (&k, &n) in &s.shots_used {
            *dist.entry(k).or_default() += n;
        }
    }
    dist
}

/// Accuracy percentage (0..=100) among replies that were not truncated, or
/// `None` when there were no non-truncated replies.
fn non_truncated_accuracy(
    correct: u32,
    wrong: u32,
    truncated: u32,
    truncated_correct: u32,
) -> Option<f64> {
    let non_truncated = (correct + wrong).saturating_sub(truncated);
    if non_truncated > 0 {
        Some(correct.saturating_sub(truncated_correct) as f64 / non_truncated as f64 * 100.0)
    } else {
        None
    }
}

/// Rounded-index percentile from a sorted slice, matching the quantile
/// formula used in `kl_divergence` and `replay::runner`. Returns `0` for
/// an empty slice.
fn percentile_u32(sorted: &[u32], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (pct / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)] as u64
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn format_duration(d: Duration) -> String {
    let total_secs = d.as_secs();
    let days = total_secs / 86400;
    let hours = (total_secs % 86400) / 3600;
    let minutes = (total_secs % 3600) / 60;
    let seconds = total_secs % 60;

    let mut parts = Vec::new();
    if days > 0 {
        parts.push(format!("{} days", days));
    }
    if hours > 0 {
        parts.push(format!("{} hours", hours));
    }
    if minutes > 0 {
        parts.push(format!("{} minutes", minutes));
    }
    if seconds > 0 || parts.is_empty() {
        parts.push(format!("{} seconds", seconds));
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    fn sample_config() -> Config {
        toml::from_str("[endpoint]\nbase_url = \"http://localhost:8080/v1\"\n[inference]\n[load]\n")
            .unwrap()
    }

    fn read_json_report(dir: &Path) -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(dir.join("report.json")).unwrap()).unwrap()
    }

    #[test]
    fn shots_distribution_sums_categories() {
        let mut a = CategoryStats::default();
        a.shots_used.insert(5, 10);
        a.shots_used.insert(4, 2);
        let mut b = CategoryStats::default();
        b.shots_used.insert(5, 3);
        b.shots_used.insert(0, 1);
        let stats = HashMap::from([("a".to_string(), a), ("b".to_string(), b)]);
        let dist = shots_distribution(&stats);
        assert_eq!(dist, BTreeMap::from([(0, 1), (4, 2), (5, 13)]));
    }

    #[test]
    fn percentile_u32_handles_single_and_multi_element_slices() {
        assert_eq!(percentile_u32(&[], 50.0), 0);
        assert_eq!(percentile_u32(&[42], 50.0), 42);
        assert_eq!(percentile_u32(&[42], 95.0), 42);
        let values: Vec<u32> = (0..=20).map(|i| i * 10).collect();
        assert_eq!(percentile_u32(&values, 50.0), 100);
        assert_eq!(percentile_u32(&values, 95.0), 190);
        // Fractional indices (0.5 * 9 = 4.5 -> 5, 0.95 * 9 = 8.55 -> 9) distinguish round from floor.
        let ten: Vec<u32> = (1..=10).collect();
        assert_eq!(percentile_u32(&ten, 50.0), 6);
        assert_eq!(percentile_u32(&ten, 95.0), 10);
    }

    #[test]
    fn json_report_includes_truncation_no_answer_and_non_truncated_accuracy() {
        let dir = tempfile::tempdir().unwrap();

        // math: 3 correct (1 truncated_correct), 3 wrong (1 truncated + no_answer, 1 non-truncated + no_answer),
        // 1 error, 1 skipped.
        // Replies = 6, truncated = 2 -> non_truncated = 4, non_truncated_correct = 2 -> 50.0%.
        // Overall total = 8, accuracy = 3/8 = 37.5%.
        let math = CategoryStats {
            correct: 3,
            wrong: 3,
            extraction_failures: 2,
            errors: 1,
            skipped: 1,
            shots_used: BTreeMap::from([(5, 6)]),
            truncated: 2,
            truncated_correct: 1,
            no_answer: 2,
        };

        // physics: 2 replies, both truncated (0 correct, 2 wrong, 2 no_answer) -> non_truncated_accuracy = null.
        let physics = CategoryStats {
            correct: 0,
            wrong: 2,
            extraction_failures: 2,
            errors: 0,
            skipped: 0,
            shots_used: BTreeMap::from([(5, 2)]),
            truncated: 2,
            truncated_correct: 0,
            no_answer: 2,
        };

        // biology: 2 non-truncated replies, both correct -> 100.0%.
        let biology = CategoryStats {
            correct: 2,
            wrong: 0,
            extraction_failures: 0,
            errors: 0,
            skipped: 0,
            shots_used: BTreeMap::from([(5, 2)]),
            truncated: 0,
            truncated_correct: 0,
            no_answer: 0,
        };

        let stats = HashMap::from([
            ("math".to_string(), math),
            ("physics".to_string(), physics),
            ("biology".to_string(), biology),
        ]);
        let tokens = TokenStats::default();
        generate_json_report(
            &sample_config(),
            "test-model",
            &stats,
            &tokens,
            Duration::from_secs(10),
            dir.path(),
        );

        let report = read_json_report(dir.path());

        // Per-category checks
        assert_eq!(report["categories"]["math"]["truncated"], 2);
        assert_eq!(report["categories"]["math"]["no_answer"], 2);
        assert_eq!(report["categories"]["math"]["non_truncated_accuracy"], 50.0);

        assert_eq!(report["categories"]["physics"]["truncated"], 2);
        assert_eq!(report["categories"]["physics"]["no_answer"], 2);
        assert!(report["categories"]["physics"]["non_truncated_accuracy"].is_null());

        assert_eq!(report["categories"]["biology"]["truncated"], 0);
        assert_eq!(report["categories"]["biology"]["no_answer"], 0);
        assert_eq!(
            report["categories"]["biology"]["non_truncated_accuracy"],
            100.0
        );

        // Overall checks:
        // replies = 6 + 2 + 2 = 10, truncated = 4 -> non_truncated = 6.
        // non_truncated_correct = (3 - 1) + (0 - 0) + (2 - 0) = 4 -> 4/6 = 66.67%
        // (distinct from macro average of [50.0, 100.0] = 75.0% and from overall accuracy 5/12 = 41.67%).
        assert_eq!(report["overall"]["truncated"], 4);
        assert_eq!(report["overall"]["no_answer"], 4);
        assert_eq!(report["overall"]["non_truncated_accuracy"], 66.67);
        assert_eq!(report["overall"]["accuracy"], 41.67);
    }

    #[test]
    fn json_report_overall_non_truncated_accuracy_is_null_when_all_replies_truncated() {
        let dir = tempfile::tempdir().unwrap();
        let stats = HashMap::from([(
            "math".to_string(),
            CategoryStats {
                correct: 1,
                wrong: 2,
                extraction_failures: 2,
                errors: 1,
                skipped: 1,
                shots_used: BTreeMap::from([(5, 3)]),
                truncated: 3,
                truncated_correct: 1,
                no_answer: 2,
            },
        )]);
        generate_report(
            &sample_config(),
            "test-model",
            &stats,
            &TokenStats::default(),
            Duration::from_secs(5),
            dir.path(),
        );

        let report = read_json_report(dir.path());
        assert_eq!(report["overall"]["truncated"], 3);
        assert_eq!(report["overall"]["no_answer"], 2);
        assert!(report["overall"]["non_truncated_accuracy"].is_null());
        let txt = std::fs::read_to_string(dir.path().join("report.txt")).unwrap();
        assert!(txt.contains("Truncated (finish_reason=length): 3"));
        assert!(txt.contains("No answer text: 2"));
        assert!(txt.contains("Non-truncated accuracy: n/a (0 non-truncated replies)"));
    }

    #[test]
    fn json_report_includes_completion_token_p50_and_p95() {
        let dir = tempfile::tempdir().unwrap();
        let stats = HashMap::from([(
            "math".to_string(),
            CategoryStats {
                correct: 21,
                ..Default::default()
            },
        )]);

        // Unsorted 21 values (0..=20 scaled, skewed tail) so min, p50, average, p95, max are all distinct.
        let completion_tokens = vec![
            4096, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240, 250,
            260, 270, 280, 1000,
        ];
        let prompt_tokens = vec![50; completion_tokens.len()];
        let tokens = TokenStats {
            prompt_tokens,
            completion_tokens,
        };

        generate_json_report(
            &sample_config(),
            "test-model",
            &stats,
            &tokens,
            Duration::from_secs(10),
            dir.path(),
        );

        let report = read_json_report(dir.path());
        let comp = &report["tokens"]["completion"];
        // Sorted: [100, 110, ..., 280 (idx 18), 1000 (idx 19), 4096 (idx 20)]
        // idx(p50) = round(0.5 * 20) = 10 -> 200
        // idx(p95) = round(0.95 * 20) = 19 -> 1000
        assert_eq!(comp["min"], 100);
        assert_eq!(comp["p50"], 200);
        assert_eq!(comp["p95"], 1000);
        assert_eq!(comp["max"], 4096);
    }

    #[test]
    fn json_report_records_subset_seed_and_rule_only_when_seeded() {
        let stats = HashMap::from([("math".to_string(), CategoryStats::default())]);
        let dir = tempfile::tempdir().unwrap();
        let config = sample_config();
        generate_json_report(
            &config,
            "m",
            &stats,
            &TokenStats::default(),
            Duration::ZERO,
            dir.path(),
        );
        let unseeded = read_json_report(dir.path());
        assert!(unseeded["config"].get("subset_seed").is_none());
        assert!(unseeded["config"].get("subset_selection").is_none());

        let mut seeded = sample_config();
        seeded.load.subset = 0.05;
        seeded.load.subset_seed = Some(42);
        generate_json_report(
            &seeded,
            "m",
            &stats,
            &TokenStats::default(),
            Duration::ZERO,
            dir.path(),
        );
        let report = read_json_report(dir.path());
        assert_eq!(report["config"]["subset"], 0.05);
        assert_eq!(report["config"]["subset_seed"], 42);
        assert_eq!(
            report["config"]["subset_selection"],
            crate::mmlu_pro::dataset::SEEDED_RULE
        );
    }

    #[test]
    fn old_report_consumer_deserializes_new_report_json() {
        // Mirrors a pre-v0.1.26 consumer that reads only the legacy fields.
        #[derive(Debug, Deserialize)]
        struct OldReport {
            #[allow(dead_code)]
            timestamp: String,
            config: OldConfig,
            overall: OldCounts,
            shots_used: BTreeMap<String, u32>,
            categories: BTreeMap<String, OldCounts>,
            elapsed_seconds: f64,
            tokens: OldTokens,
        }

        #[derive(Debug, Deserialize)]
        struct OldConfig {
            model: String,
            base_url: String,
            temperature: f32,
            top_p: f32,
            max_tokens: u32,
            concurrent_requests: usize,
            subset: f64,
            mode: String,
            num_shots: usize,
            max_context_tokens: Option<u32>,
        }

        #[derive(Debug, Deserialize)]
        struct OldCounts {
            correct: u32,
            wrong: u32,
            errors: u32,
            skipped: u32,
            total: u32,
            accuracy: f64,
            extraction_failures: u32,
        }

        #[derive(Debug, Deserialize)]
        struct OldTokens {
            prompt: OldTokenSummary,
            completion: OldTokenSummary,
        }

        #[derive(Debug, Deserialize)]
        struct OldTokenSummary {
            min: u64,
            max: u64,
            average: f64,
            total: u64,
            tokens_per_second: f64,
        }

        let dir = tempfile::tempdir().unwrap();
        let stats = HashMap::from([(
            "math".to_string(),
            CategoryStats {
                correct: 2,
                wrong: 1,
                extraction_failures: 1,
                errors: 0,
                skipped: 0,
                shots_used: BTreeMap::from([(5, 3)]),
                truncated: 1,
                truncated_correct: 0,
                no_answer: 1,
            },
        )]);
        let tokens = TokenStats {
            prompt_tokens: vec![100, 120, 140],
            completion_tokens: vec![20, 50, 4096],
        };

        generate_json_report(
            &sample_config(),
            "test-model",
            &stats,
            &tokens,
            Duration::from_secs(10),
            dir.path(),
        );

        let raw = std::fs::read_to_string(dir.path().join("report.json")).unwrap();
        let old: OldReport = serde_json::from_str(&raw).unwrap();

        assert_eq!(old.config.model, "test-model");
        assert_eq!(old.config.base_url, "http://localhost:8080/v1");
        assert_eq!(old.config.temperature, 0.0);
        assert_eq!(old.config.top_p, 1.0);
        assert_eq!(old.config.max_tokens, 4096);
        assert_eq!(old.config.concurrent_requests, 1);
        assert_eq!(old.config.subset, 1.0);
        assert_eq!(old.config.mode, "chat");
        assert_eq!(old.config.num_shots, 5);
        assert_eq!(old.config.max_context_tokens, None);
        assert_eq!(old.overall.correct, 2);
        assert_eq!(old.overall.wrong, 1);
        assert_eq!(old.overall.errors, 0);
        assert_eq!(old.overall.skipped, 0);
        assert_eq!(old.overall.total, 3);
        assert_eq!(old.overall.accuracy, 66.67);
        assert_eq!(old.overall.extraction_failures, 1);
        assert_eq!(old.shots_used.get("5"), Some(&3));
        assert_eq!(old.categories["math"].correct, 2);
        assert_eq!(old.categories["math"].total, 3);
        assert_eq!(old.elapsed_seconds, 10.0);
        assert_eq!(old.tokens.prompt.min, 100);
        assert_eq!(old.tokens.prompt.max, 140);
        assert_eq!(old.tokens.prompt.average, 120.0);
        assert_eq!(old.tokens.prompt.total, 360);
        assert_eq!(old.tokens.prompt.tokens_per_second, 36.0);
        assert_eq!(old.tokens.completion.min, 20);
        assert_eq!(old.tokens.completion.max, 4096);
        assert_eq!(old.tokens.completion.average, 1388.67);
        assert_eq!(old.tokens.completion.total, 4166);
        assert_eq!(old.tokens.completion.tokens_per_second, 416.6);
    }
}
