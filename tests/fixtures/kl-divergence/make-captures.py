"""Write the kl-divergence test captures from the llama-server fixtures.

Usage (from the repository root):

    python3 -I tests/fixtures/kl-divergence/make-captures.py tests/fixtures

Writes {chat,raw,forced}-{baseline,candidate}.jsonl beside this script.

Every baseline top-k list is a real llama-server response from
llama-server/qwen3.5-0.8b-q2_k/ (see that directory's README). The candidate
is the baseline passed through `perturb`, a deterministic change to the
probabilities that also drops the two least likely entries and adds two
tokens the baseline does not have, so the comparison has non-zero KL,
censored positions and remainders on both sides. Only one model was
captured, so a real second model's response was not available.

Records are written the way `llm-perf logprobs` writes them: prompt_index,
prompt, tokens (id, token, logprob, top_logprobs[id, token, logprob]),
forced-mode fields, then mode last.
"""
import json
import math
import os
import sys

FIXTURES = sys.argv[1]
OUT = os.path.dirname(os.path.abspath(__file__))


def cases(name):
    path = os.path.join(FIXTURES, "llama-server", "qwen3.5-0.8b-q2_k", name)
    out = {}
    with open(path) as f:
        for line in f:
            v = json.loads(line)
            if "case" in v:
                out[v["case"]] = v
    return out


COMPLETIONS = cases("completions-logprobs.jsonl")
FORCED = cases("completion-forced.jsonl")


def entries_completions(case):
    """`choices[0].logprobs.content` of a /completions or /chat/completions case."""
    return COMPLETIONS[case]["response"]["choices"][0]["logprobs"]["content"]


def entries_forced(case):
    return FORCED[case]["response"]["completion_probabilities"]


def top(t):
    return {"id": t["id"], "token": t["token"], "logprob": t["logprob"]}


def token(e, tops):
    return {"id": e["id"], "token": e["token"], "logprob": e["logprob"], "top_logprobs": tops}


def perturb(tops, seed):
    """A candidate top-k list from a baseline one: each probability scaled by
    a factor in [0.55, 1.45], the two least likely entries dropped, two new
    tokens added at 0.4 and 0.2 times the smallest kept probability, the
    total scaled down to at most 0.97 when it exceeds that, and the list
    sorted by logprob, descending. A single-entry list is scaled only."""
    probs = []
    for i, t in enumerate(tops):
        f = 1.0 + 0.45 * math.sin(1.7 * i + 0.9 * seed + 0.3)
        probs.append((t, math.exp(t["logprob"]) * f))
    if len(probs) > 2:
        probs = probs[:-2]
        floor = min(p for _, p in probs)
        for j, scale in enumerate((0.4, 0.2)):
            new = {"id": 900000 + 10 * seed + j, "token": f"<cand-{seed}-{j}>"}
            probs.append((new, floor * scale))
    total = sum(p for _, p in probs)
    if total > 0.97:
        probs = [(t, p * 0.97 / total) for t, p in probs]
    probs.sort(key=lambda tp: -tp[1])
    return [{"id": t["id"], "token": t["token"], "logprob": math.log(p)} for t, p in probs]


def record(i, prompt, toks, mode, forced=None):
    r = {"prompt_index": i, "prompt": prompt, "tokens": toks}
    if forced:
        r.update(forced)
    r["mode"] = mode
    return r


def pair(spec, mode):
    """spec: list of (prompt_index, prompt, entries, candidate_keep) where
    candidate_keep is the number of positions the candidate keeps (None for
    all, 0 to leave the passage out of the candidate)."""
    base, cand = [], []
    seed = 0
    for i, prompt, entries, keep in spec:
        b_toks, c_toks = [], []
        for e in entries:
            tops = [top(t) for t in e["top_logprobs"]]
            b_toks.append(token(e, tops))
            c_toks.append(token(e, perturb(tops, seed)))
            seed += 1
        base.append(record(i, prompt, b_toks, mode))
        if keep != 0:
            cand.append(record(i, prompt, c_toks[:keep], mode))
    return base, cand


def write(name, records):
    with open(os.path.join(OUT, name), "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def prompt_of(case):
    req = COMPLETIONS[case]["request"]
    return req.get("prompt") or req["messages"][-1]["content"]


# Positions with a repeated token string (the 20 "�" entries and two " "
# entries with ids 78449 and 220) come from the forced fixture's
# non_ascii_forced case; chat and raw captures match by string, so they put
# the repeats through the string path too.
NON_ASCII = entries_forced("non_ascii_forced")
NON_ASCII_TEXT = FORCED["non_ascii_tokenize"]["request"]["content"]

chat_spec = [
    (0, prompt_of("chat_same_prompt"), entries_completions("chat_same_prompt"), None),
    (1, NON_ASCII_TEXT, NON_ASCII, None),
    (2, prompt_of("max_tokens_2"), entries_completions("max_tokens_2"), 1),
    (3, prompt_of("top20"), entries_completions("top20"), 0),
]
raw_spec = [
    (0, prompt_of("legacy_logprobs_int"), entries_completions("legacy_logprobs_int"), None),
    (1, prompt_of("top20"), entries_completions("top20"), None),
    (2, prompt_of("cjk"), entries_completions("cjk"), None),
    (3, prompt_of("top_partial_utf8"), entries_completions("top_partial_utf8"), None),
    (4, prompt_of("logprobs_bool_true"), entries_completions("logprobs_bool_true"), None),
    (5, NON_ASCII_TEXT, NON_ASCII, None),
]

for mode, spec in (("chat", chat_spec), ("raw", raw_spec)):
    b, c = pair(spec, mode)
    write(f"{mode}-baseline.jsonl", b)
    write(f"{mode}-candidate.jsonl", c)

# Forced: the ascii_forced passage (C = 21, K = 8) as two passages. The
# second reuses the same response, so both passages score the same ids.
ascii_ids = FORCED["ascii_tokenize"]["response"]["tokens"]
ascii_req = FORCED["ascii_forced"]["request"]
c_tok = len(ascii_req["prompt"])
k_tok = ascii_req["n_predict"]
scored = ascii_ids[c_tok : c_tok + k_tok]
text = FORCED["ascii_tokenize"]["request"]["content"]
fields = {"context_tokens": c_tok, "scored_tokens": k_tok, "scored_ids": scored}
f_base, f_cand = [], []
seed = 100
for i in range(2):
    b_toks, c_toks = [], []
    for e in entries_forced("ascii_forced"):
        tops = [top(t) for t in e["top_logprobs"]]
        b_toks.append(token(e, tops))
        c_toks.append(token(e, perturb(tops, seed)))
        seed += 1
    f_base.append(record(i, text, b_toks, "forced", fields))
    f_cand.append(record(i, text, c_toks, "forced", fields))
write("forced-baseline.jsonl", f_base)
write("forced-candidate.jsonl", f_cand)
