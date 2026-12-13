# qwen3.5-0.8b-q2_k fixtures

Both files start with a `_meta` line that gives the server build, the model,
the server command and the script that wrote them.

## completion-forced.jsonl

Forced (grammar-constrained) `/completion` responses for teacher-forced KL,
from llama-server b12977-1579b0254 on macOS arm64 (Metal). Model file
`Qwen3.5-0.8B-Claude-4.6-Opus-Reasoning-Distilled-Q2_K.gguf`, sha256
`820a4f86de7dbbbbe5851984ca3f944fcecd3f815f146f5680da3cc2d76b42a3`.

Regenerate with:

```sh
llama-server -m <gguf> --port 18093 -c 2048 -np 1
python3 -I tests/fixtures/llama-server/capture-completion-forced.py http://127.0.0.1:18093 <gguf> \
  > tests/fixtures/llama-server/qwen3.5-0.8b-q2_k/completion-forced.jsonl
```

The forced request is the body slipway's `harness/kl-tf/capture.py`
`forced_request` sends: `{prompt: ids[0:C], n_predict: K, temperature: 0,
n_probs: 20, grammar: "root ::= <[s0]> ... <[s(K-1)]>", cache_prompt: false}`,
where `ids` is the `/tokenize` response for `{"content": text, "add_special": true}`
and `s = ids[C:C+K]`.

Cases:

- `ascii_tokenize`, `ascii_forced`: an ASCII passage, C = 21, K = 8. The
  first four forced tokens (`phone`, ` quietly`, ` banana`, ` river`) are not
  in the top 20.
- `ascii_log_base_check`: the same context, one unconstrained token with
  `post_sampling_probs: true` and a neutral sampler chain, which returns
  linear `prob` values.
- `non_ascii_tokenize`, `non_ascii_forced`: C = 8, K = 8, with U+1D538 (𝔸) in
  the scored span. The tokenizer splits it over three tokens: 78449
  (`20 f0 9d`), 242 (`94`), 116 (`b8`).
- `non_ascii_position_check`: one unconstrained token after `ids[0:C+3]`,
  the prefix that ends before 116.

What the capture shows:

- The response carries `completion_probabilities`, one entry per generated
  token. Entry keys: `id`, `token`, `logprob`, `bytes`, `top_logprobs`.
  `top_logprobs[]` keys: `id`, `token`, `logprob`, `bytes`. There is no
  `probs` key.
- `/tokenize` with `add_special: true` returns `{"tokens": [ids]}` and adds no
  BOS for this model.
- Each entry's `id` is the forced token, including the four that are not in
  `top_logprobs`; the entry's `logprob` is then below every top-20 value.
- `top_logprobs` is the model's distribution without the grammar (it holds
  tokens the grammar forbids), sorted by `logprob` descending.
- Logprobs are natural logs: `exp(logprob)` in `ascii_forced` entry 0 matches
  `prob` in `ascii_log_base_check` to within 0.12% for all 20 tokens.
- `non_ascii_forced` has 6 entries for K = 8. The entries for 78449 and 242,
  the tokens that end mid-character, are missing. The entry with `id` 116 has
  `token` " 𝔸" and `bytes` `[32, 240, 157, 148, 184]` (all three tokens),
  while its `logprob` and `top_logprobs` are for 116's position: they match
  `non_ascii_position_check` (same 20 ids, three adjacent pairs swapped,
  largest logprob difference 0.027).
- A top-20 alternative that is a lone continuation byte has `token` "�"
  (U+FFFD); one that is an incomplete multi-byte prefix (54362, `f0 9d`) has
  `token` "". Its `bytes` are correct in both cases.
- Two captures in a row on one server gave identical lines apart from `ts`
  and `timings`.
