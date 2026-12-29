# kl-divergence fixtures

Captures and reports for `tests/kl_divergence_golden.rs` and the
cross-check test in `src/kl_divergence.rs`.

## Captures

`{chat,raw,forced}-{baseline,candidate}.jsonl`, written by:

```sh
python3 -I tests/fixtures/kl-divergence/make-captures.py tests/fixtures
```

Every baseline top-k list is a real llama-server response from
`../llama-server/qwen3.5-0.8b-q2_k/`. The candidate is the same list changed
by the script's `perturb`: probabilities scaled, the two least likely
entries dropped and two new tokens added, so the pairs have non-zero KL,
censored positions and remainders on both sides. Only one model was
captured, so no second model's response was available.

- chat: `chat_same_prompt`, the six entries of `non_ascii_forced` (one
  position repeats `�` 20 times with 20 ids, another has `" "` for ids
  78449 and 220), `max_tokens_2` with the candidate cut to one position, and
  `top20` with no candidate record (skipped).
- raw: `legacy_logprobs_int`, `top20`, `cjk`, `top_partial_utf8`,
  `logprobs_bool_true` (top-1), and the six entries of `non_ascii_forced`.
- forced: the `ascii_forced` response (C = 21, K = 8, top-20) as passages 0
  and 1.

The chat and raw captures take some lists from `/completions` and
`/completion` responses. The KL computation reads only the top-k lists, and
those endpoints return entries of the same shape as `/chat/completions`.

## Reports

- `golden-0.1.22-{chat,raw}.json`: llm-perf 0.1.22's report on the chat and
  raw pairs, from a build of tag `v0.1.22` (8a8d44f):

  ```sh
  git worktree add --detach <dir> v0.1.22
  (cd <dir> && cargo build --locked)
  <dir>/target/debug/llm-perf kl-divergence \
    tests/fixtures/kl-divergence/chat-baseline.jsonl \
    tests/fixtures/kl-divergence/chat-candidate.jsonl \
    --format json --output tests/fixtures/kl-divergence/golden-0.1.22-chat.json
  ```

  and the same for `raw`. 0.1.22 sums in `HashMap` order, so another run
  of it can differ from these files in the last bits. The test allows 1e-9
  relative plus 1e-15 absolute and allows only the keys added since:
  `censored_mass_mean` and the `top1_*` keys (top level and `per_prompt`).
- `golden-{chat,raw,forced}.json`: the current report on each pair, written
  on macOS arm64. The test requires three runs on one machine to be
  byte-identical, and each report to match its golden within 1e-9 relative
  plus 1e-15 absolute: `f64::ln` and `exp` use the platform libm, so other
  platforms differ in the last bits. Regenerate with the current build's `llm-perf
  kl-divergence <mode>-baseline.jsonl <mode>-candidate.jsonl --format json
  --output golden-<mode>.json` after a deliberate change to the report.
  The `top1_*` keys were added to these files by hand, leaving the other
  values as written on macOS.

## Cross-check with klmath.py

`klmath-crosscheck.json` holds one position (passage 0, position 0 of the
forced pair: 20 entries per side, keyed by id, Q remainder 0.176) and the
result of slipway's `harness/kl-tf/klmath.py` `position_kl` on it. It was
written once by hand with CPython 3.13.18:

```sh
git -C <slipway> show origin/master:harness/kl-tf/klmath.py > <dir>/klmath.py
python3.13 -I tests/fixtures/kl-divergence/klmath-crosscheck.py <dir> \
  > tests/fixtures/kl-divergence/klmath-crosscheck.json
```

The file records the Python version, the command and the klmath.py commit.
