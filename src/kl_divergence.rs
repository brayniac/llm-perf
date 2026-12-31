use anyhow::Result;
use serde::Serialize;
use std::collections::HashMap;
use std::path::Path;

use crate::config::LogprobsMode;
use crate::logprobs::{LogprobRecord, load_logprob_file};

/// Small epsilon for smoothing to avoid log(0)
const EPSILON: f64 = 1e-10;

/// Per-position KL divergence value
#[derive(Debug, Clone, Serialize)]
pub struct PositionKl {
    pub position: usize,
    pub kl_divergence: f64,
}

/// Per-prompt KL divergence breakdown
#[derive(Debug, Clone, Serialize)]
pub struct PromptKl {
    pub prompt_index: usize,
    pub mean_kl: f64,
    pub max_kl: f64,
    pub num_positions: usize,
    /// This prompt's positions in the top-1 comparison: those where both
    /// sides have at least one `top_logprobs` entry. See
    /// [`KlReport::top1_positions`].
    pub top1_positions: usize,
    /// Positions among `top1_positions` where the two top-1 tokens differ.
    pub top1_flips: usize,
    /// `top1_flips / top1_positions`, or `null` when `top1_positions` is 0.
    pub top1_flip_rate: Option<f64>,
}

/// Aggregate KL divergence statistics
#[derive(Debug, Clone, Serialize)]
pub struct KlReport {
    /// The `[logprobs]` mode both captures were made in.
    pub mode: LogprobsMode,
    pub num_prompts_compared: usize,
    pub num_positions_compared: usize,
    pub num_prompts_skipped: usize,
    /// Positions where a token in the baseline's top-N fell outside the
    /// candidate's, so its probability was bounded rather than observed. A
    /// non-zero share means the aggregate is an estimate, not a measurement:
    /// it can understate the full divergence, but it is not guaranteed to be
    /// below it (the remainder bucket can push a censored position above its
    /// full KL). Read it next to `mean`.
    pub num_positions_censored: usize,
    /// `num_positions_censored / num_positions_compared`, for convenience.
    pub censored_fraction: f64,
    /// Mean over positions of the censored mass: the summed baseline
    /// probability of baseline top-N entries missing from the candidate's
    /// top-N. Zero at an uncensored position.
    pub censored_mass_mean: f64,
    /// Positions in the top-1 comparison: the positions counted in
    /// `num_positions_compared` where both sides have at least one
    /// `top_logprobs` entry. A position where either list is empty has no
    /// top-1 token on that side; it is left out of this count and of
    /// `top1_flips`, and counted in `top1_positions_unavailable`, so it never
    /// counts as agreement.
    pub top1_positions: usize,
    /// Positions among `top1_positions` where the first `top_logprobs` entries
    /// of the two sides differ: by `id` when both entries have one, else by
    /// token string. llama-server returns the entries in descending order of
    /// probability, so the first is the top-1 token. The order is not checked:
    /// the count is wrong for a server that lists another token first, as vLLM
    /// does with the sampled token.
    pub top1_flips: usize,
    /// `top1_flips / top1_positions`, or `null` when `top1_positions` is 0.
    pub top1_flip_rate: Option<f64>,
    /// Positions in `num_positions_compared` left out of the top-1
    /// comparison because the baseline's or the candidate's `top_logprobs`
    /// list is empty. `top1_positions + top1_positions_unavailable ==
    /// num_positions_compared`.
    pub top1_positions_unavailable: usize,
    /// Positions among `top1_positions` compared by token string because the
    /// first entry on one side or both has no `id` (a capture written before
    /// ids were recorded, or from a server that sends none). Two ids with the
    /// same piece text count as equal at such a position.
    pub top1_positions_by_token: usize,
    /// Forced mode: the number of context tokens C every passage was sent with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_tokens: Option<u32>,
    /// Forced mode: the number of scored tokens K per passage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scored_tokens: Option<u32>,
    /// Forced mode: the largest number of `top_logprobs` entries at any
    /// position, equal in the two captures.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_n: Option<usize>,
    pub aggregate: AggregateStats,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_prompt: Option<Vec<PromptKl>>,
}

/// Aggregate statistics across all token positions
#[derive(Debug, Clone, Serialize)]
pub struct AggregateStats {
    pub mean: f64,
    pub median: f64,
    pub std_dev: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

/// Run the KL divergence comparison subcommand
pub fn run_kl_divergence(
    baseline_path: &Path,
    candidate_path: &Path,
    format: &str,
    output: Option<&Path>,
) -> Result<()> {
    let baseline = load_logprob_file(baseline_path)?;
    let candidate = load_logprob_file(candidate_path)?;

    if baseline.is_empty() {
        anyhow::bail!("Baseline file is empty: {}", baseline_path.display());
    }
    if candidate.is_empty() {
        anyhow::bail!("Candidate file is empty: {}", candidate_path.display());
    }
    check_same_mode(&baseline, baseline_path, &candidate, candidate_path)?;

    let include_per_prompt = format == "json";
    let report = compute_kl_report(&baseline, &candidate, include_per_prompt)?;

    match format {
        "json" => {
            let json = serde_json::to_string_pretty(&report)?;
            if let Some(path) = output {
                std::fs::write(path, &json)?;
                println!("KL divergence report written to {}", path.display());
            } else {
                println!("{}", json);
            }
        }
        _ => {
            print_console_report(&report, baseline_path, candidate_path);
            if let Some(path) = output {
                let json = serde_json::to_string_pretty(&report)?;
                std::fs::write(path, &json)?;
                println!("\nDetailed report written to {}", path.display());
            }
        }
    }

    Ok(())
}

/// The mode every record in one capture was made in. Fails when the records
/// disagree, as in two captures concatenated into one file.
fn capture_mode(records: &[LogprobRecord], path: &Path) -> Result<LogprobsMode> {
    let first = records.first().map(|r| r.mode).unwrap_or_default();
    if let Some(other) = records.iter().find(|r| r.mode != first) {
        anyhow::bail!(
            "{} mixes {} and {} records (prompt_index {}); a capture must be made in one mode",
            path.display(),
            first.as_str(),
            other.mode.as_str(),
            other.prompt_index
        );
    }
    Ok(first)
}

/// Refuse to compare a chat capture with a raw one. They measure different
/// distributions: the first token of a chat reply, and the token that follows
/// the untemplated prompt.
fn check_same_mode(
    baseline: &[LogprobRecord],
    baseline_path: &Path,
    candidate: &[LogprobRecord],
    candidate_path: &Path,
) -> Result<()> {
    let b = capture_mode(baseline, baseline_path)?;
    let c = capture_mode(candidate, candidate_path)?;
    if b != c {
        anyhow::bail!(
            "baseline {} is a {} capture and candidate {} is a {} capture; \
             capture both with the same [logprobs] mode",
            baseline_path.display(),
            b.as_str(),
            candidate_path.display(),
            c.as_str()
        );
    }
    Ok(())
}

/// The C, K and top-N a pair of forced captures shares, once
/// [`check_forced_pair`] has passed.
struct ForcedShape {
    context_tokens: u32,
    scored_tokens: u32,
    top_n: usize,
}

/// Refuse a pair of forced captures that do not score the same tokens: a
/// passage missing from either side or present twice, C or K that differ or
/// are missing, `scored_ids` that differ at any position, a record whose
/// token count is not K, or a different top-N. Forced mode never compares
/// the first `min(len)` positions, as chat and raw mode do.
fn check_forced_pair(
    baseline: &[LogprobRecord],
    candidate: &[LogprobRecord],
) -> Result<ForcedShape> {
    fn index<'a>(
        records: &'a [LogprobRecord],
        side: &str,
    ) -> Result<HashMap<usize, &'a LogprobRecord>> {
        let mut map = HashMap::new();
        for r in records {
            if map.insert(r.prompt_index, r).is_some() {
                anyhow::bail!(
                    "{side} has passage {} more than once; a forced capture has one record \
                     per passage",
                    r.prompt_index
                );
            }
        }
        Ok(map)
    }
    let b_map = index(baseline, "baseline")?;
    let c_map = index(candidate, "candidate")?;
    for (side, have, other) in [("candidate", &b_map, &c_map), ("baseline", &c_map, &b_map)] {
        let mut missing: Vec<usize> = have
            .keys()
            .filter(|i| !other.contains_key(i))
            .copied()
            .collect();
        missing.sort_unstable();
        if let Some(first) = missing.first() {
            anyhow::bail!(
                "the {side} has no record for passage {first} ({} passage(s) missing); \
                 forced captures must cover the same passages",
                missing.len()
            );
        }
    }

    let shape = |r: &LogprobRecord, side: &str| -> Result<(u32, u32)> {
        match (r.context_tokens, r.scored_tokens) {
            (Some(c), Some(k)) => Ok((c, k)),
            _ => anyhow::bail!(
                "{side} passage {} is a forced record without context_tokens and \
                 scored_tokens",
                r.prompt_index
            ),
        }
    };
    let Some(first) = baseline.first() else {
        anyhow::bail!("the baseline has no records");
    };
    let (c0, k0) = shape(first, "baseline")?;
    let mut top_n = [0usize; 2];
    for (b, c) in baseline.iter().map(|b| (b, c_map[&b.prompt_index])) {
        let i = b.prompt_index;
        for (side, r) in [("baseline", b), ("candidate", c)] {
            let (rc, rk) = shape(r, side)?;
            if (rc, rk) != (c0, k0) {
                anyhow::bail!(
                    "{side} passage {i} has context_tokens = {rc}, scored_tokens = {rk}; \
                     baseline passage {} has context_tokens = {c0}, scored_tokens = {k0}",
                    first.prompt_index
                );
            }
            if r.tokens.len() != k0 as usize {
                anyhow::bail!(
                    "{side} passage {i} has {} token entries for scored_tokens = {k0}",
                    r.tokens.len()
                );
            }
        }
        match (&b.scored_ids, &c.scored_ids) {
            (Some(bs), Some(cs)) => {
                if let Some(j) = (0..bs.len().max(cs.len())).find(|&j| bs.get(j) != cs.get(j)) {
                    anyhow::bail!(
                        "passage {i}: scored_ids differ at position {j} (baseline {:?}, \
                         candidate {:?}); the two captures scored different tokens",
                        bs.get(j),
                        cs.get(j)
                    );
                }
            }
            _ => anyhow::bail!("passage {i} is a forced record without scored_ids"),
        }
        for (n, r) in top_n.iter_mut().zip([b, c]) {
            let m = r.tokens.iter().map(|t| t.top_logprobs.len()).max();
            *n = (*n).max(m.unwrap_or(0));
        }
    }
    if top_n[0] != top_n[1] {
        anyhow::bail!(
            "the baseline has top-{} logprobs and the candidate top-{}; capture both with \
             the same top_logprobs",
            top_n[0],
            top_n[1]
        );
    }
    Ok(ForcedShape {
        context_tokens: c0,
        scored_tokens: k0,
        top_n: top_n[0],
    })
}

/// Compute KL divergence report comparing baseline and candidate logprob records
fn compute_kl_report(
    baseline: &[LogprobRecord],
    candidate: &[LogprobRecord],
    include_per_prompt: bool,
) -> Result<KlReport> {
    // `run_kl_divergence` has checked that every record has this mode.
    let mode = baseline.first().map(|r| r.mode).unwrap_or_default();
    let forced = match mode {
        LogprobsMode::Forced => Some(check_forced_pair(baseline, candidate)?),
        LogprobsMode::Chat | LogprobsMode::Raw => None,
    };
    let key = match mode {
        LogprobsMode::Forced => KeyBy::Id,
        LogprobsMode::Chat | LogprobsMode::Raw => KeyBy::Token,
    };

    // Index candidate records by prompt_index for matching
    let candidate_map: HashMap<usize, &LogprobRecord> =
        candidate.iter().map(|r| (r.prompt_index, r)).collect();

    let mut all_kl_values: Vec<f64> = Vec::new();

    let mut censored_positions: usize = 0;
    let mut censored_mass_sum: f64 = 0.0;
    let mut top1 = Top1Counts::default();
    let mut per_prompt_results: Vec<PromptKl> = Vec::new();
    let mut skipped = 0;

    for base_record in baseline {
        let Some(cand_record) = candidate_map.get(&base_record.prompt_index) else {
            skipped += 1;
            log::warn!(
                "No matching candidate for prompt_index {}; skipping",
                base_record.prompt_index
            );
            continue;
        };

        // In forced mode `check_forced_pair` has made the lengths equal.
        let num_positions = base_record.tokens.len().min(cand_record.tokens.len());
        if num_positions == 0 {
            skipped += 1;
            continue;
        }

        if base_record.tokens.len() != cand_record.tokens.len() {
            log::debug!(
                "prompt_index {}: baseline has {} tokens, candidate has {}; comparing first {}",
                base_record.prompt_index,
                base_record.tokens.len(),
                cand_record.tokens.len(),
                num_positions
            );
        }

        let mut prompt_kl_values: Vec<f64> = Vec::new();
        let mut prompt_top1 = Top1Counts::default();

        for pos in 0..num_positions {
            let base_token = &base_record.tokens[pos];
            let cand_token = &cand_record.tokens[pos];

            let r = compute_position_kl(&base_token.top_logprobs, &cand_token.top_logprobs, key)
                .map_err(|e| {
                    anyhow::anyhow!(
                        "prompt_index {} position {pos}: {e}",
                        base_record.prompt_index
                    )
                })?;
            if r.censored {
                censored_positions += 1;
            }
            censored_mass_sum += r.censored_mass;
            prompt_top1.add(compare_top1(
                &base_token.top_logprobs,
                &cand_token.top_logprobs,
            ));
            prompt_kl_values.push(r.kl);
            all_kl_values.push(r.kl);
        }

        top1.merge(&prompt_top1);

        if include_per_prompt && !prompt_kl_values.is_empty() {
            let mean_kl = prompt_kl_values.iter().sum::<f64>() / prompt_kl_values.len() as f64;
            let max_kl = prompt_kl_values
                .iter()
                .cloned()
                .fold(f64::NEG_INFINITY, f64::max);

            per_prompt_results.push(PromptKl {
                prompt_index: base_record.prompt_index,
                mean_kl,
                max_kl,
                num_positions: prompt_kl_values.len(),
                top1_positions: prompt_top1.positions,
                top1_flips: prompt_top1.flips,
                top1_flip_rate: prompt_top1.rate(),
            });
        }
    }

    if all_kl_values.is_empty() {
        anyhow::bail!("No matching prompt pairs found between baseline and candidate");
    }

    let num_positions = all_kl_values.len();
    let aggregate = compute_aggregate_stats(&mut all_kl_values);

    Ok(KlReport {
        mode,
        num_prompts_compared: baseline.len() - skipped,
        num_positions_compared: num_positions,
        num_prompts_skipped: skipped,
        num_positions_censored: censored_positions,
        censored_fraction: censored_positions as f64 / num_positions as f64,
        censored_mass_mean: censored_mass_sum / num_positions as f64,
        top1_positions: top1.positions,
        top1_flips: top1.flips,
        top1_flip_rate: top1.rate(),
        top1_positions_unavailable: top1.unavailable,
        top1_positions_by_token: top1.by_token,
        context_tokens: forced.as_ref().map(|f| f.context_tokens),
        scored_tokens: forced.as_ref().map(|f| f.scored_tokens),
        top_n: forced.as_ref().map(|f| f.top_n),
        aggregate,
        per_prompt: if include_per_prompt {
            Some(per_prompt_results)
        } else {
            None
        },
    })
}

/// How the top-1 tokens of the two sides at one position compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Top1 {
    /// Both first entries have an `id`, and they are equal (`flip` false) or
    /// not.
    ById { flip: bool },
    /// The first entry on one side or both has no `id`, so the token strings
    /// were compared.
    ByToken { flip: bool },
    /// The baseline's or the candidate's `top_logprobs` list is empty: no
    /// top-1 token to compare.
    Unavailable,
}

/// Compare the first `top_logprobs` entries of the two sides. llama-server
/// returns the entries in descending order of probability, so the first is
/// the top-1 token, whatever the top-N. The order is not checked: the result
/// is wrong for a server that lists another token first, as vLLM does with
/// the sampled token.
fn compare_top1(p_top: &[crate::client::TopLogprob], q_top: &[crate::client::TopLogprob]) -> Top1 {
    let (Some(p), Some(q)) = (p_top.first(), q_top.first()) else {
        return Top1::Unavailable;
    };
    match (p.id, q.id) {
        (Some(a), Some(b)) => Top1::ById { flip: a != b },
        _ => Top1::ByToken {
            flip: p.token != q.token,
        },
    }
}

/// Running top-1 counts, for one prompt or the whole report.
#[derive(Debug, Clone, Copy, Default)]
struct Top1Counts {
    positions: usize,
    flips: usize,
    unavailable: usize,
    by_token: usize,
}

impl Top1Counts {
    fn add(&mut self, t: Top1) {
        match t {
            Top1::ById { flip } => {
                self.positions += 1;
                self.flips += usize::from(flip);
            }
            Top1::ByToken { flip } => {
                self.positions += 1;
                self.by_token += 1;
                self.flips += usize::from(flip);
            }
            Top1::Unavailable => self.unavailable += 1,
        }
    }

    fn merge(&mut self, o: &Self) {
        self.positions += o.positions;
        self.flips += o.flips;
        self.unavailable += o.unavailable;
        self.by_token += o.by_token;
    }

    fn rate(&self) -> Option<f64> {
        (self.positions > 0).then_some(self.flips as f64 / self.positions as f64)
    }
}

/// KL for one position, plus whether it was censored.
#[derive(Debug, Clone, Copy)]
struct PositionKlResult {
    kl: f64,
    /// True when at least one token in P fell outside Q's top-N, so its
    /// probability was bounded rather than observed.
    censored: bool,
    /// The summed P probability of the entries that fell outside Q's top-N.
    censored_mass: f64,
}

/// How [`compute_position_kl`] matches a P entry with a Q entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyBy {
    /// By token id; every entry must have one. Forced mode: two ids with the
    /// same piece text stay apart.
    Id,
    /// By token string. Chat and raw mode, whose stored baselines have no ids.
    Token,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key<'a> {
    Id(u32),
    Token(&'a str),
}

/// One side of a position: each entry's key and probability in slice
/// (response) order, whether the entry is the last one with its key, and a
/// lookup from key to the last entry's probability.
struct Side<'a> {
    entries: Vec<(Key<'a>, f64, bool)>,
    lookup: HashMap<Key<'a>, f64>,
}

impl<'a> Side<'a> {
    fn new(top: &'a [crate::client::TopLogprob], key: KeyBy, side: &str) -> Result<Self> {
        let mut keys = Vec::with_capacity(top.len());
        for t in top {
            keys.push(match key {
                KeyBy::Token => Key::Token(t.token.as_str()),
                KeyBy::Id => match t.id {
                    Some(id) => Key::Id(id),
                    None => anyhow::bail!(
                        "{side} top_logprobs entry {:?} has no id; forced mode matches by id",
                        t.token
                    ),
                },
            });
        }
        // Built by insertion, so a repeated key maps to its last value, as
        // 0.1.22's `collect()` into a `HashMap` did.
        let mut lookup = HashMap::with_capacity(top.len());
        let mut last = HashMap::with_capacity(top.len());
        for (i, (k, t)) in keys.iter().zip(top).enumerate() {
            lookup.insert(*k, t.logprob.exp());
            last.insert(*k, i);
        }
        let entries = keys
            .iter()
            .zip(top)
            .enumerate()
            .map(|(i, (k, t))| (*k, t.logprob.exp(), last[k] == i))
            .collect();
        Ok(Self { entries, lookup })
    }

    /// Entries in slice order, skipping an entry whose key appears again
    /// later in the slice, so each key counts once with its last value.
    fn live(&self) -> impl Iterator<Item = (Key<'a>, f64)> + '_ {
        self.entries
            .iter()
            .filter(|(_, _, is_last)| *is_last)
            .map(|(k, p, _)| (*k, *p))
    }
}

/// Compute KL(P || Q) for a single token position using top_logprobs
///
/// Converts logprobs to probability distributions and adds a remainder bucket
/// for tokens outside the top-N. Entries are matched by `key`: token id in
/// forced mode (a missing id is an error), token string in chat and raw mode.
///
/// The sums, Q's floor and the KL loop iterate `p_top` and `q_top` in slice
/// order, so the result is the same on every run. A key that appears more
/// than once in a slice counts once, with its last value. A chat or raw top-k
/// list can repeat a token string (byte-fallback pieces, or partial UTF-8
/// replaced by U+FFFD).
///
/// A token present in P but missing from Q's top-N is *censored*, not absent:
/// all we know is that its probability is below the smallest one Q did return.
/// Substituting a fixed epsilon (1e-10) for it fabricates a constant — with a
/// confident baseline it contributes ln(1e10) = 23.03 no matter how wrong Q
/// actually is, and the bias is one-directional because the epsilon sits far
/// below anything the window could contain. So substitute Q's own smallest
/// returned probability instead, which makes each censored term a defensible
/// *lower bound* on the true contribution. `censored` reports when this
/// happened, and `censored_mass` how much P probability it covered, since the
/// aggregate alone cannot express how much of it is bounded rather than
/// measured. See issue #173.
///
/// The position's value as a whole is not a lower bound on the full KL. At a
/// censored position the remainder bucket compares P's mass outside P's top-N
/// with Q's mass outside Q's own top-N, which is not a coarse-graining of the
/// same tokens and can push the value up. That can outweigh the floor
/// substitution, so a censored position (and a censored aggregate) is an
/// estimate that can be above or below the full divergence; see
/// `censored_position_can_exceed_full_kl`.
fn compute_position_kl(
    p_top: &[crate::client::TopLogprob],
    q_top: &[crate::client::TopLogprob],
    key: KeyBy,
) -> Result<PositionKlResult> {
    if p_top.is_empty() {
        return Ok(PositionKlResult {
            kl: 0.0,
            censored: false,
            censored_mass: 0.0,
        });
    }

    let p = Side::new(p_top, key, "baseline")?;
    let q = Side::new(q_top, key, "candidate")?;

    // Compute remainder probabilities for tokens outside top-N
    let mut p_sum = 0.0;
    for (_, prob) in p.live() {
        p_sum += prob;
    }
    let mut q_sum = 0.0;
    for (_, prob) in q.live() {
        q_sum += prob;
    }
    let p_remainder = (1.0 - p_sum).max(0.0);
    let q_remainder = (1.0 - q_sum).max(0.0);

    // Ceiling for a token Q didn't return: it cannot be more likely than the
    // least likely token Q *did* return. Falls back to EPSILON only when Q is
    // empty, where there is no window to bound against.
    let q_floor = q
        .live()
        .map(|(_, prob)| prob)
        .fold(f64::INFINITY, f64::min)
        .min(1.0);
    let q_floor = if q_floor.is_finite() {
        q_floor
    } else {
        EPSILON
    };

    // KL(P || Q) = Σ P(t) × ln(P(t) / Q(t))
    let mut kl = 0.0;
    let mut censored = false;
    let mut censored_mass = 0.0;

    for (token, p_prob) in p.live() {
        if p_prob <= 0.0 {
            continue;
        }
        let q_prob = match q.lookup.get(&token).copied() {
            Some(q) => q,
            None => {
                censored = true;
                censored_mass += p_prob;
                q_floor
            }
        };
        let q_prob = q_prob.max(EPSILON);
        kl += p_prob * (p_prob / q_prob).ln();
    }

    // Add remainder bucket contribution if P has significant remainder mass
    if p_remainder > EPSILON {
        let q_rem = q_remainder.max(EPSILON);
        kl += p_remainder * (p_remainder / q_rem).ln();
    }

    Ok(PositionKlResult {
        kl: kl.max(0.0), // KL divergence is non-negative
        censored,
        censored_mass,
    })
}

/// Compute aggregate statistics from a vector of values
fn compute_aggregate_stats(values: &mut [f64]) -> AggregateStats {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let std_dev = variance.sqrt();

    let median = percentile(values, 50.0);
    let p95 = percentile(values, 95.0);
    let p99 = percentile(values, 99.0);
    let max = values.last().copied().unwrap_or(0.0);

    AggregateStats {
        mean,
        median,
        std_dev,
        p95,
        p99,
        max,
    }
}

/// Compute percentile from a sorted slice
fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (pct / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Print a human-readable KL divergence report to console
fn print_console_report(report: &KlReport, baseline_path: &Path, candidate_path: &Path) {
    println!("KL Divergence Report");
    println!("====================");
    println!();
    println!("  Baseline:  {}", baseline_path.display());
    println!("  Candidate: {}", candidate_path.display());
    println!("  Mode:      {}", report.mode.as_str());
    println!();
    println!("  Prompts compared: {}", report.num_prompts_compared);
    println!("  Prompts skipped:  {}", report.num_prompts_skipped);
    println!("  Token positions:  {}", report.num_positions_compared);
    println!(
        "  Censored:         {} ({:.1}%)",
        report.num_positions_censored,
        report.censored_fraction * 100.0
    );
    match report.top1_flip_rate {
        Some(rate) => println!(
            "  Top-1 flips:      {} of {} ({:.2}%)",
            report.top1_flips,
            report.top1_positions,
            rate * 100.0
        ),
        None => println!("  Top-1 flips:      n/a (no position with top_logprobs on both sides)"),
    }
    if report.top1_positions_unavailable > 0 {
        println!(
            "  Top-1 not compared: {} (empty top_logprobs on one side or both)",
            report.top1_positions_unavailable
        );
    }
    if report.top1_positions_by_token > 0 {
        println!(
            "  Top-1 by token text: {} (an entry without id)",
            report.top1_positions_by_token
        );
    }
    println!();
    println!("  Aggregate KL Divergence (nats):");
    println!("    Mean:    {:.6}", report.aggregate.mean);
    println!("    Median:  {:.6}", report.aggregate.median);
    println!("    Std Dev: {:.6}", report.aggregate.std_dev);
    println!("    P95:     {:.6}", report.aggregate.p95);
    println!("    P99:     {:.6}", report.aggregate.p99);
    println!("    Max:     {:.6}", report.aggregate.max);
    println!();
    if report.censored_fraction > 0.0 {
        println!(
            "  NOTE: {:.1}% of positions had a baseline token outside the candidate's\n\
             \x20       top-N window. Their probability is bounded by the smallest the\n\
             \x20       candidate returned, so these figures are an ESTIMATE: they can\n\
             \x20       understate the true divergence but are not guaranteed to be\n\
             \x20       below it. Raise top_logprobs to narrow the window.",
            report.censored_fraction * 100.0
        );
        println!();
    }
    println!("  Interpretation:");

    let mean = report.aggregate.mean;
    if mean < 0.01 {
        println!("    KL < 0.01: Distributions are nearly identical.");
        println!("    Quantization has minimal impact on output quality.");
    } else if mean < 0.1 {
        println!("    0.01 <= KL < 0.1: Small divergence.");
        println!("    Minor differences in token probabilities; outputs likely similar.");
    } else if mean < 0.5 {
        println!("    0.1 <= KL < 0.5: Moderate divergence.");
        println!("    Noticeable differences in token distributions; may affect output quality.");
    } else {
        println!("    KL >= 0.5: Large divergence.");
        println!("    Significant differences in output distributions; quality may be degraded.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::{TokenLogprob, TopLogprob};

    fn make_top_logprob(token: &str, logprob: f64) -> TopLogprob {
        TopLogprob {
            id: None,
            token: token.to_string(),
            logprob,
        }
    }

    #[test]
    fn test_identical_distributions() {
        let top = vec![
            make_top_logprob("hello", -0.1),
            make_top_logprob("world", -2.0),
            make_top_logprob("foo", -3.0),
        ];
        let kl = compute_position_kl(&top, &top, KeyBy::Token).unwrap().kl;
        assert!(
            kl < 1e-6,
            "KL of identical distributions should be ~0, got {}",
            kl
        );
    }

    #[test]
    fn test_different_distributions() {
        let p = vec![
            make_top_logprob("hello", -0.1), // ~0.905
            make_top_logprob("world", -3.0), // ~0.050
        ];
        let q = vec![
            make_top_logprob("hello", -1.0), // ~0.368
            make_top_logprob("world", -1.5), // ~0.223
        ];
        let kl = compute_position_kl(&p, &q, KeyBy::Token).unwrap().kl;
        assert!(kl > 0.0, "KL of different distributions should be positive");
    }

    #[test]
    fn test_missing_token_in_q() {
        // Realistic censoring: the baseline is confident about a token that is
        // nowhere in Q's window, and its probability exceeds Q's floor.
        let p = vec![
            make_top_logprob("hello", -0.1), // ~0.905
            make_top_logprob("world", -3.0),
        ];
        let q = vec![
            make_top_logprob("other", -0.1),
            make_top_logprob("things", -3.0), // "hello" and "world" both missing
        ];
        let r = compute_position_kl(&p, &q, KeyBy::Token).unwrap();
        assert!(r.kl > 0.0, "Missing token should increase KL");
        assert!(r.censored, "a token outside Q's top-N is censored");
    }

    #[test]
    fn censored_token_is_bounded_by_q_floor_not_by_epsilon() {
        // The regression from issue #173. P is confident about a token Q never
        // returned. The old code substituted EPSILON = 1e-10, contributing
        // ln(1e10) = 23.03 regardless of how wrong Q actually was.
        let p = vec![make_top_logprob("alpha", -0.0001)]; // ~1.0
        let q = vec![
            make_top_logprob("beta", -1.0),
            make_top_logprob("gamma", -6.0), // floor ~0.00248
        ];
        let r = compute_position_kl(&p, &q, KeyBy::Token).unwrap();
        assert!(r.censored);

        let epsilon_ceiling = (1.0f64 / 1e-10).ln(); // 23.0259
        assert!(
            r.kl < epsilon_ceiling / 2.0,
            "bounded by Q's floor, not epsilon: got {} (epsilon ceiling {})",
            r.kl,
            epsilon_ceiling
        );
        // ~ln(1/0.00248) = 6.0, i.e. Q's own smallest returned probability.
        assert!((r.kl - 6.0).abs() < 0.2, "expected ~6.0, got {}", r.kl);
    }

    #[test]
    fn censored_position_can_exceed_full_kl() {
        // A censored position is an estimate, not a lower bound on the full KL.
        // Full distributions over {a, b, c, d}:
        //   P = (0.50, 0.20, 0.19, 0.11), Q = (0.30, 0.05, 0.55, 0.10).
        // With N = 2, P's top-2 is [a, b] and Q's is [c, a]: b is censored and
        // scored at Q's floor 0.30, and P's remainder 0.30 is compared with
        // Q's 0.15 (mass outside Q's own top-2).
        let p = vec![
            make_top_logprob("a", 0.50f64.ln()),
            make_top_logprob("b", 0.20f64.ln()),
        ];
        let q = vec![
            make_top_logprob("c", 0.55f64.ln()),
            make_top_logprob("a", 0.30f64.ln()),
        ];
        let r = compute_position_kl(&p, &q, KeyBy::Token).unwrap();
        assert!(r.censored);

        let p_full = [0.50f64, 0.20, 0.19, 0.11];
        let q_full = [0.30f64, 0.05, 0.55, 0.10];
        let full: f64 = p_full
            .iter()
            .zip(q_full)
            .map(|(p, q)| p * (p / q).ln())
            .sum();

        assert!((r.kl - 0.382).abs() < 1e-3, "{r:?}");
        assert!((full - 0.341).abs() < 1e-3, "{full}");
        assert!(r.kl > full, "censored {} vs full {full}", r.kl);
    }

    #[test]
    fn uncensored_position_is_not_flagged() {
        let top = vec![
            make_top_logprob("hello", -0.1),
            make_top_logprob("world", -2.0),
        ];
        let r = compute_position_kl(&top, &top, KeyBy::Token).unwrap();
        assert!(!r.censored, "every P token was present in Q");
        assert!(r.kl < 1e-6);
    }

    #[test]
    fn report_counts_censored_positions() {
        // One position fully observed, one censored → fraction 0.5.
        let tok = |tops: Vec<TopLogprob>| TokenLogprob {
            id: None,
            token: "t".into(),
            logprob: -0.1,
            top_logprobs: tops,
        };
        let shared = vec![make_top_logprob("a", -0.1), make_top_logprob("b", -2.0)];
        let elsewhere = vec![make_top_logprob("x", -0.1), make_top_logprob("y", -2.0)];
        let baseline = vec![LogprobRecord {
            prompt_index: 0,
            prompt: String::new(),
            tokens: vec![tok(shared.clone()), tok(shared.clone())],
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode: LogprobsMode::Chat,
        }];
        let candidate = vec![LogprobRecord {
            prompt_index: 0,
            prompt: String::new(),
            tokens: vec![tok(shared.clone()), tok(elsewhere)],
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode: LogprobsMode::Chat,
        }];
        let rep = compute_kl_report(&baseline, &candidate, false).unwrap();
        assert_eq!(rep.num_positions_compared, 2);
        assert_eq!(rep.num_positions_censored, 1);
        assert!((rep.censored_fraction - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_empty_p() {
        let kl = compute_position_kl(&[], &[make_top_logprob("a", -1.0)], KeyBy::Token)
            .unwrap()
            .kl;
        assert_eq!(kl, 0.0);
    }

    #[test]
    fn test_compute_report() {
        let baseline = vec![LogprobRecord {
            prompt_index: 0,
            prompt: "test".to_string(),
            tokens: vec![TokenLogprob {
                id: None,
                token: "hello".to_string(),
                logprob: -0.5,
                top_logprobs: vec![
                    make_top_logprob("hello", -0.5),
                    make_top_logprob("hi", -2.0),
                ],
            }],
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode: LogprobsMode::Chat,
        }];
        let candidate = vec![LogprobRecord {
            prompt_index: 0,
            prompt: "test".to_string(),
            tokens: vec![TokenLogprob {
                id: None,
                token: "hello".to_string(),
                logprob: -0.5,
                top_logprobs: vec![
                    make_top_logprob("hello", -0.5),
                    make_top_logprob("hi", -2.0),
                ],
            }],
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode: LogprobsMode::Chat,
        }];

        let report = compute_kl_report(&baseline, &candidate, true).unwrap();
        assert_eq!(report.num_prompts_compared, 1);
        assert_eq!(report.num_prompts_skipped, 0);
        assert!(report.aggregate.mean < 1e-6);
    }

    fn record(prompt_index: usize, mode: LogprobsMode) -> LogprobRecord {
        LogprobRecord {
            prompt_index,
            prompt: String::new(),
            tokens: vec![TokenLogprob {
                id: None,
                token: "a".into(),
                logprob: -0.1,
                top_logprobs: vec![make_top_logprob("a", -0.1)],
            }],
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode,
        }
    }

    fn write_capture(dir: &Path, name: &str, records: &[LogprobRecord]) -> std::path::PathBuf {
        let path = dir.join(name);
        let lines: Vec<String> = records
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect();
        std::fs::write(&path, lines.join("\n")).unwrap();
        path
    }

    #[test]
    fn chat_and_raw_captures_are_not_compared() {
        let dir = tempfile::tempdir().unwrap();
        let chat = write_capture(dir.path(), "chat.jsonl", &[record(0, LogprobsMode::Chat)]);
        let raw = write_capture(dir.path(), "raw.jsonl", &[record(0, LogprobsMode::Raw)]);
        let out = dir.path().join("report.json");
        for (b, c) in [(&chat, &raw), (&raw, &chat)] {
            let err = run_kl_divergence(b, c, "json", Some(&out))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("capture both with the same [logprobs] mode"),
                "{err}"
            );
            assert!(!out.exists(), "no report is written");
        }
    }

    #[test]
    fn same_mode_captures_are_compared() {
        let dir = tempfile::tempdir().unwrap();
        for mode in [LogprobsMode::Chat, LogprobsMode::Raw] {
            let b = write_capture(dir.path(), "b.jsonl", &[record(0, mode)]);
            let c = write_capture(dir.path(), "c.jsonl", &[record(0, mode)]);
            let out = dir.path().join("report.json");
            run_kl_divergence(&b, &c, "json", Some(&out)).unwrap();
            let report: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
            assert_eq!(report["mode"], mode.as_str());
            std::fs::remove_file(&out).unwrap();
        }
    }

    #[test]
    fn capture_without_mode_counts_as_chat() {
        // A file written before records carried `mode`.
        let dir = tempfile::tempdir().unwrap();
        let line = r#"{"prompt_index":0,"prompt":"","tokens":[{"token":"a","logprob":-0.1,"top_logprobs":[{"token":"a","logprob":-0.1}]}]}"#;
        let old = dir.path().join("old.jsonl");
        std::fs::write(&old, line).unwrap();
        let chat = write_capture(dir.path(), "chat.jsonl", &[record(0, LogprobsMode::Chat)]);
        let raw = write_capture(dir.path(), "raw.jsonl", &[record(0, LogprobsMode::Raw)]);
        let out = dir.path().join("report.json");
        run_kl_divergence(&old, &chat, "json", Some(&out)).unwrap();
        let err = run_kl_divergence(&old, &raw, "json", None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("is a chat capture"), "{err}");
    }

    #[test]
    fn capture_with_mixed_modes_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mixed = write_capture(
            dir.path(),
            "mixed.jsonl",
            &[record(0, LogprobsMode::Raw), record(1, LogprobsMode::Chat)],
        );
        let raw = write_capture(dir.path(), "raw.jsonl", &[record(0, LogprobsMode::Raw)]);
        let err = run_kl_divergence(&raw, &mixed, "json", None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("mixes raw and chat records (prompt_index 1)"),
            "{err}"
        );
    }

    fn top(token: &str, id: Option<u32>, prob: f64) -> TopLogprob {
        TopLogprob {
            id,
            token: token.to_string(),
            logprob: prob.ln(),
        }
    }

    #[test]
    fn forced_mode_keeps_two_ids_with_the_same_string_apart() {
        // ids 78449 and 220 both decode to " " (fixture
        // `completion-forced.jsonl`, case `non_ascii_forced`).
        let p = vec![top(" ", Some(78449), 0.5), top(" ", Some(220), 0.3)];
        let q = vec![top(" ", Some(78449), 0.3), top(" ", Some(220), 0.5)];
        // By id: 0.5 ln(0.5/0.3) + 0.3 ln(0.3/0.5) + 0.2 ln(0.2/0.2)
        //      = 0.2 ln(5/3) = 0.10216512475319814.
        let by_id = compute_position_kl(&p, &q, KeyBy::Id).unwrap();
        assert!((by_id.kl - 0.10216512475319814).abs() < 1e-12, "{by_id:?}");
        assert!(!by_id.censored);
        // By string the two entries merge into one " " per side (last value
        // wins: P 0.3, Q 0.5), which gives 0.3 ln(0.3/0.5) + 0.7 ln(0.7/0.5).
        let by_token = compute_position_kl(&p, &q, KeyBy::Token).unwrap();
        assert!((by_token.kl - by_id.kl).abs() > 0.01, "{by_token:?}");
    }

    #[test]
    fn forced_mode_refuses_an_entry_without_id() {
        let p = vec![top("a", Some(1), 0.5)];
        let q = vec![top("a", None, 0.5)];
        let err = compute_position_kl(&p, &q, KeyBy::Id)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("candidate top_logprobs entry \"a\" has no id"),
            "{err}"
        );
    }

    #[test]
    fn repeated_token_string_counts_once_with_its_last_value() {
        // P = [b 0.05, a 0.30, x 0.10, b 0.20], Q = [b 0.01, a 0.40, b 0.25, c 0.05].
        // Each repeated key counts once with its last value, as 0.1.22's
        // HashMap built by collect() kept it:
        //   P: a 0.30, x 0.10, b 0.20; sum 0.60, p_rem 0.40
        //   Q: a 0.40, b 0.25, c 0.05; sum 0.70, q_rem 0.30, q_floor 0.05
        //   x is missing from Q, so it is censored and scored at q_floor.
        //   KL = 0.3 ln(0.3/0.4) + 0.1 ln(0.1/0.05) + 0.2 ln(0.2/0.25)
        //      + 0.4 ln(0.4/0.3) = 0.053454215038330685
        // Counting the earlier copies instead changes it at each site:
        //   P sum: p_rem 0.35;  Q sum: q_rem 0.29;
        //   q_floor: 0.01 (Q's earlier b is its smallest value);
        //   KL loop: adds 0.05 ln(0.05/0.25).
        let p = vec![
            top("b", None, 0.05),
            top("a", None, 0.30),
            top("x", None, 0.10),
            top("b", None, 0.20),
        ];
        let q = vec![
            top("b", None, 0.01),
            top("a", None, 0.40),
            top("b", None, 0.25),
            top("c", None, 0.05),
        ];
        let r = compute_position_kl(&p, &q, KeyBy::Token).unwrap();
        assert!((r.kl - 0.053454215038330685).abs() < 1e-12, "got {}", r.kl);
        assert!(r.censored);
        assert!((r.censored_mass - 0.10).abs() < 1e-12, "{r:?}");
    }

    #[test]
    fn censored_mass_on_two_positions() {
        // Position 0: P [a 0.5, b 0.3], Q [a 0.6, c 0.2]; b is censored: 0.3.
        // Position 1: P [a 0.7, b 0.1, d 0.05], Q [e 0.5, f 0.3]; every P
        // entry is censored: 0.85. Mean over the two positions: 0.575.
        let p0 = vec![top("a", None, 0.5), top("b", None, 0.3)];
        let q0 = vec![top("a", None, 0.6), top("c", None, 0.2)];
        let p1 = vec![
            top("a", None, 0.7),
            top("b", None, 0.1),
            top("d", None, 0.05),
        ];
        let q1 = vec![top("e", None, 0.5), top("f", None, 0.3)];
        let r0 = compute_position_kl(&p0, &q0, KeyBy::Token).unwrap();
        let r1 = compute_position_kl(&p1, &q1, KeyBy::Token).unwrap();
        assert!((r0.censored_mass - 0.3).abs() < 1e-12, "{r0:?}");
        assert!((r1.censored_mass - 0.85).abs() < 1e-12, "{r1:?}");

        let tok = |tops: Vec<TopLogprob>| TokenLogprob {
            id: None,
            token: "t".into(),
            logprob: -0.1,
            top_logprobs: tops,
        };
        let rec = |a: Vec<TopLogprob>, b: Vec<TopLogprob>| LogprobRecord {
            prompt_index: 0,
            prompt: String::new(),
            tokens: vec![tok(a), tok(b)],
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode: LogprobsMode::Chat,
        };
        let rep = compute_kl_report(&[rec(p0, p1)], &[rec(q0, q1)], false).unwrap();
        assert!((rep.censored_mass_mean - 0.575).abs() < 1e-12, "{rep:?}");
        assert_eq!(rep.num_positions_censored, 2);
    }

    /// A forced record for passage `i` scoring `ids`, with C = 4 and one
    /// top-2 entry per position.
    fn forced(i: usize, ids: &[u32]) -> LogprobRecord {
        LogprobRecord {
            prompt_index: i,
            prompt: String::new(),
            tokens: ids
                .iter()
                .map(|&id| TokenLogprob {
                    id: Some(id),
                    token: format!("t{id}"),
                    logprob: -0.5,
                    top_logprobs: vec![
                        top(&format!("t{id}"), Some(id), 0.6),
                        top("same", Some(id + 1000), 0.2),
                    ],
                })
                .collect(),
            context_tokens: Some(4),
            scored_tokens: Some(ids.len() as u32),
            scored_ids: Some(ids.to_vec()),
            mode: LogprobsMode::Forced,
        }
    }

    fn forced_err(b: &[LogprobRecord], c: &[LogprobRecord]) -> String {
        compute_kl_report(b, c, true).unwrap_err().to_string()
    }

    #[test]
    fn forced_pair_reports_c_k_and_top_n() {
        let b = [forced(0, &[1, 2, 3]), forced(1, &[4, 5, 6])];
        let rep = compute_kl_report(&b, &b, true).unwrap();
        assert_eq!(rep.mode, LogprobsMode::Forced);
        assert_eq!(rep.context_tokens, Some(4));
        assert_eq!(rep.scored_tokens, Some(3));
        assert_eq!(rep.top_n, Some(2));
        assert_eq!(rep.num_positions_compared, 6);
        assert!(rep.aggregate.max < 1e-12);
    }

    #[test]
    fn forced_pair_with_different_scored_ids_is_refused() {
        let err = forced_err(&[forced(0, &[1, 2, 3])], &[forced(0, &[1, 2, 9])]);
        assert!(
            err.contains("passage 0: scored_ids differ at position 2"),
            "{err}"
        );
    }

    #[test]
    fn forced_pair_with_a_missing_passage_is_refused() {
        let two = [forced(0, &[1, 2]), forced(1, &[3, 4])];
        let one = [forced(0, &[1, 2])];
        let err = forced_err(&two, &one);
        assert!(
            err.contains("the candidate has no record for passage 1"),
            "{err}"
        );
        let err = forced_err(&one, &two);
        assert!(
            err.contains("the baseline has no record for passage 1"),
            "{err}"
        );
    }

    #[test]
    fn forced_pair_with_different_k_is_refused() {
        let err = forced_err(&[forced(0, &[1, 2, 3])], &[forced(0, &[1, 2])]);
        assert!(err.contains("scored_tokens = 2"), "{err}");
    }

    #[test]
    fn forced_pair_with_a_token_count_other_than_k_is_refused() {
        // C, K and scored_ids agree; the candidate holds one entry fewer
        // than K. It must be refused, never compared over min(len).
        let mut c = forced(0, &[1, 2, 3]);
        c.tokens.pop();
        let err = forced_err(&[forced(0, &[1, 2, 3])], &[c]);
        assert!(
            err.contains("candidate passage 0 has 2 token entries for scored_tokens = 3"),
            "{err}"
        );
    }

    #[test]
    fn forced_report_keys_by_id() {
        // compute_kl_report must choose id keys for forced records: ids
        // 78449 and 220 both decode to " ". By id the position KL is
        // 0.2 ln(5/3) (forced_mode_keeps_two_ids_with_the_same_string_apart);
        // by string the two entries merge and it differs by more than 0.01.
        let rec = |a: f64, b: f64| {
            let mut r = forced(0, &[78449]);
            r.tokens[0].token = " ".to_string();
            r.tokens[0].top_logprobs = vec![top(" ", Some(78449), a), top(" ", Some(220), b)];
            r
        };
        let rep = compute_kl_report(&[rec(0.5, 0.3)], &[rec(0.3, 0.5)], true).unwrap();
        assert_eq!(rep.num_positions_compared, 1);
        assert!(
            (rep.aggregate.mean - 0.10216512475319814).abs() < 1e-12,
            "{rep:?}"
        );
    }

    #[test]
    fn forced_pair_with_different_c_is_refused() {
        let mut c = forced(0, &[1, 2]);
        c.context_tokens = Some(5);
        let err = forced_err(&[forced(0, &[1, 2])], &[c]);
        assert!(err.contains("context_tokens = 5"), "{err}");
    }

    #[test]
    fn forced_pair_with_a_repeated_passage_is_refused() {
        let err = forced_err(&[forced(0, &[1]), forced(0, &[1])], &[forced(0, &[1])]);
        assert!(
            err.contains("baseline has passage 0 more than once"),
            "{err}"
        );
    }

    #[test]
    fn forced_pair_with_different_top_n_is_refused() {
        let mut c = forced(0, &[1, 2]);
        c.tokens[1].top_logprobs.pop();
        c.tokens[0].top_logprobs.push(top("extra", Some(77), 0.01));
        let err = forced_err(&[forced(0, &[1, 2])], &[c]);
        assert!(
            err.contains("top-2 logprobs and the candidate top-3"),
            "{err}"
        );
    }

    #[test]
    fn forced_capture_with_a_line_that_does_not_parse_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let good = write_capture(dir.path(), "good.jsonl", &[forced(0, &[1])]);
        let mut lines = std::fs::read_to_string(&good).unwrap();
        lines.push_str("\n{\"prompt_index\":1,\"mode\":\"forced\"}\n");
        let bad = dir.path().join("bad.jsonl");
        std::fs::write(&bad, &lines).unwrap();
        let err = run_kl_divergence(&good, &bad, "json", None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("line 2"), "{err}");
        assert!(err.contains("a forced capture must parse in full"), "{err}");

        // A line truncated mid-write is not JSON, so only the other records
        // show the file is forced.
        let mut lines = std::fs::read_to_string(&good).unwrap();
        lines.push_str("\n{\"prompt_index\":1,\"mo\n");
        let truncated = dir.path().join("truncated.jsonl");
        std::fs::write(&truncated, &lines).unwrap();
        let err = load_logprob_file(&truncated).unwrap_err().to_string();
        assert!(err.contains("line 2"), "{err}");
        assert!(err.contains("a forced capture must parse in full"), "{err}");

        // A file whose only forced line fails to parse: the line itself
        // declares the mode.
        let only_bad = dir.path().join("only-bad.jsonl");
        std::fs::write(&only_bad, "{\"prompt_index\":1,\"mode\":\"forced\"}\n").unwrap();
        let err = load_logprob_file(&only_bad).unwrap_err().to_string();
        assert!(err.contains("line 1"), "{err}");
        assert!(err.contains("a forced capture must parse in full"), "{err}");

        // The same bad line in a chat capture is skipped with a warning.
        let chat = write_capture(dir.path(), "chat.jsonl", &[record(0, LogprobsMode::Chat)]);
        let mut lines = std::fs::read_to_string(&chat).unwrap();
        lines.push_str("\nnot json\n");
        std::fs::write(&chat, &lines).unwrap();
        assert_eq!(load_logprob_file(&chat).unwrap().len(), 1);
    }

    /// Cross-check against slipway's `harness/kl-tf/klmath.py`
    /// `position_kl`, run once by hand on the same 20-entry input
    /// (`tests/fixtures/kl-divergence/klmath-crosscheck.json`, which records
    /// the command and the Python version). Python's `sum()` is compensated
    /// in CPython 3.12 and later and Rust adds in a plain loop, and the two
    /// use different `log` and `exp`, so the results agree only to rounding.
    #[test]
    fn position_kl_agrees_with_klmath() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/kl-divergence/klmath-crosscheck.json"
        ))
        .unwrap();
        let p: Vec<TopLogprob> = serde_json::from_value(fixture["p_top"].clone()).unwrap();
        let q: Vec<TopLogprob> = serde_json::from_value(fixture["q_top"].clone()).unwrap();
        assert_eq!((p.len(), q.len()), (20, 20));
        let want = &fixture["expected"];
        let r = compute_position_kl(&p, &q, KeyBy::Id).unwrap();
        let close = |got: f64, want: f64| (got - want).abs() <= 1e-9 * want.abs() + 1e-15;
        let want_kl = want["kl"].as_f64().unwrap();
        let want_mass = want["censored_mass"].as_f64().unwrap();
        assert!(close(r.kl, want_kl), "kl {} vs {want_kl}", r.kl);
        assert!(
            close(r.censored_mass, want_mass),
            "censored_mass {} vs {want_mass}",
            r.censored_mass
        );
        assert_eq!(r.censored, want["censored"].as_bool().unwrap());
    }

    /// A chat record for prompt `i` whose positions have the given
    /// `top_logprobs` lists.
    fn top1_record(i: usize, positions: Vec<Vec<TopLogprob>>) -> LogprobRecord {
        LogprobRecord {
            prompt_index: i,
            prompt: String::new(),
            tokens: positions
                .into_iter()
                .map(|tops| TokenLogprob {
                    id: None,
                    token: "t".into(),
                    logprob: -0.1,
                    top_logprobs: tops,
                })
                .collect(),
            context_tokens: None,
            scored_tokens: None,
            scored_ids: None,
            mode: LogprobsMode::Chat,
        }
    }

    #[test]
    fn top1_flip_rate_of_equal_captures_is_zero() {
        let pos = |a: u32, b: u32| vec![top("a", Some(a), 0.6), top("b", Some(b), 0.3)];
        let recs = [
            top1_record(0, vec![pos(1, 2), pos(3, 4)]),
            top1_record(1, vec![pos(5, 6)]),
        ];
        let rep = compute_kl_report(&recs, &recs, true).unwrap();
        assert_eq!(rep.top1_positions, 3);
        assert_eq!(rep.top1_flips, 0);
        assert_eq!(rep.top1_flip_rate, Some(0.0));
        assert_eq!(rep.top1_positions_unavailable, 0);
        assert_eq!(rep.top1_positions_by_token, 0);
        for p in rep.per_prompt.unwrap() {
            assert_eq!(p.top1_flips, 0);
            assert_eq!(p.top1_flip_rate, Some(0.0));
        }
    }

    #[test]
    fn top1_flip_rate_counts_differing_positions() {
        // Prompt 0: 4 positions, the top-1 id differs at positions 1 and 3.
        // Prompt 1: 1 position, the same top-1 id. Aggregate 2 of 5.
        let pos = |first: u32| vec![top("x", Some(first), 0.6), top("y", Some(99), 0.3)];
        let b = [
            top1_record(0, vec![pos(1), pos(2), pos(3), pos(4)]),
            top1_record(1, vec![pos(7)]),
        ];
        let c = [
            top1_record(0, vec![pos(1), pos(20), pos(3), pos(40)]),
            top1_record(1, vec![pos(7)]),
        ];
        let rep = compute_kl_report(&b, &c, true).unwrap();
        assert_eq!(rep.top1_positions, 5);
        assert_eq!(rep.top1_flips, 2);
        assert_eq!(rep.top1_flip_rate, Some(0.4));
        let pp = rep.per_prompt.unwrap();
        assert_eq!((pp[0].top1_positions, pp[0].top1_flips), (4, 2));
        assert_eq!(pp[0].top1_flip_rate, Some(0.5));
        assert_eq!((pp[1].top1_positions, pp[1].top1_flips), (1, 0));
        assert_eq!(pp[1].top1_flip_rate, Some(0.0));
    }

    #[test]
    fn top1_compares_ids_not_text_when_both_have_ids() {
        // Two ids that decode to the same text are different tokens.
        let b = [top1_record(0, vec![vec![top(" ", Some(78449), 0.6)]])];
        let c = [top1_record(0, vec![vec![top(" ", Some(220), 0.6)]])];
        let rep = compute_kl_report(&b, &c, false).unwrap();
        assert_eq!((rep.top1_positions, rep.top1_flips), (1, 1));
        assert_eq!(rep.top1_positions_by_token, 0);
    }

    #[test]
    fn top1_without_ids_compares_token_strings() {
        // No ids on either side; and one position where only the baseline
        // has an id, which is also compared by text.
        let b = [top1_record(
            0,
            vec![
                vec![top("a", None, 0.6), top("b", None, 0.3)],
                vec![top("a", None, 0.6), top("b", None, 0.3)],
                vec![top("c", Some(3), 0.6)],
                vec![top("c", Some(3), 0.6)],
            ],
        )];
        let c = [top1_record(
            0,
            vec![
                vec![top("a", None, 0.5), top("b", None, 0.4)],
                vec![top("b", None, 0.5), top("a", None, 0.4)],
                vec![top("c", None, 0.6)],
                vec![top("d", None, 0.6)],
            ],
        )];
        let rep = compute_kl_report(&b, &c, true).unwrap();
        assert_eq!(rep.top1_positions, 4);
        assert_eq!(rep.top1_positions_by_token, 4);
        assert_eq!(rep.top1_flips, 2);
        assert_eq!(rep.top1_flip_rate, Some(0.5));
    }

    #[test]
    fn top1_position_without_entries_is_not_counted_as_agreement() {
        // Position 0: equal top-1. Position 1: the baseline list is empty.
        // Position 2: the candidate list is empty. Positions 1 and 2 are out
        // of the denominator, so the rate is 0 of 1, not 0 of 3.
        let b = [top1_record(
            0,
            vec![vec![top("a", None, 0.6)], vec![], vec![top("a", None, 0.6)]],
        )];
        let c = [top1_record(
            0,
            vec![vec![top("a", None, 0.6)], vec![top("z", None, 0.6)], vec![]],
        )];
        let rep = compute_kl_report(&b, &c, true).unwrap();
        assert_eq!(rep.num_positions_compared, 3);
        assert_eq!(rep.top1_positions, 1);
        assert_eq!(rep.top1_positions_unavailable, 2);
        assert_eq!(rep.top1_flips, 0);
        assert_eq!(rep.top1_flip_rate, Some(0.0));
        assert_eq!(
            rep.top1_positions + rep.top1_positions_unavailable,
            rep.num_positions_compared
        );

        // A prompt whose every position is empty on one side has no rate.
        let b = [top1_record(0, vec![vec![]])];
        let c = [top1_record(0, vec![vec![top("a", None, 0.6)]])];
        let rep = compute_kl_report(&b, &c, true).unwrap();
        assert_eq!(rep.top1_positions, 0);
        assert_eq!(rep.top1_flip_rate, None);
        assert_eq!(rep.per_prompt.unwrap()[0].top1_flip_rate, None);
        let json = serde_json::to_value(compute_kl_report(&b, &c, true).unwrap()).unwrap();
        assert!(json["top1_flip_rate"].is_null(), "{json}");
        assert!(json["per_prompt"][0]["top1_flip_rate"].is_null(), "{json}");
    }

    #[test]
    fn report_keeps_its_existing_keys() {
        let recs = [top1_record(0, vec![vec![top("a", None, 0.6)]])];
        let json = serde_json::to_value(compute_kl_report(&recs, &recs, true).unwrap()).unwrap();
        for k in [
            "mode",
            "num_prompts_compared",
            "num_positions_compared",
            "num_prompts_skipped",
            "num_positions_censored",
            "censored_fraction",
            "censored_mass_mean",
            "aggregate",
            "per_prompt",
        ] {
            assert!(json.get(k).is_some(), "missing {k}: {json}");
        }
        for k in ["prompt_index", "mean_kl", "max_kl", "num_positions"] {
            assert!(
                json["per_prompt"][0].get(k).is_some(),
                "missing {k}: {json}"
            );
        }
    }
}
