"""Capture llama-server forced (grammar-constrained) /completion responses as JSON lines.

    python3 -I capture-completion-forced.py <base-url> <gguf> > completion-forced.jsonl

The server is started as

    llama-server -m <gguf> --port 18093 -c 2048 -np 1

The first line is `_meta`: server build (from /props), model file name and
sha256, the server command and this script. Each later line holds the UTC send
time, the case name, the request path, the request body, the HTTP status and
the parsed response. The response field `model` (the GGUF path) is replaced
with qwen3.5-0.8b-q2_k.gguf, as in completions-logprobs.jsonl.

Each forced case tokenizes its passage with the body
{"content": ..., "add_special": true}, then sends prompt = ids[0:C] and a
grammar that admits only ids[C:C+K] to /completion, with the body that
slipway's harness/kl-tf/capture.py `forced_request` sends:
{prompt, n_predict: K, temperature: 0, n_probs: 20, grammar, cache_prompt: false}.
"""

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1]
GGUF = sys.argv[2]
MODEL_NAME = "qwen3.5-0.8b-q2_k.gguf"
COMMAND = "llama-server -m <gguf> --port 18093 -c 2048 -np 1"

# (case, passage, C, K). The ASCII passage's scored span starts mid-word
# ("xylo|phone") and holds three unlikely words, so some forced tokens are
# outside the top 20. The non-ASCII passage's scored span holds U+1D538 (𝔸),
# which this tokenizer splits over three tokens: " \xf0\x9d", "\x94", "\xb8".
FORCED = [
    (
        "ascii",
        "The capital of France is Paris. The capital of Germany is Berlin. "
        "The capital of Italy is xylophone quietly banana river. "
        "The capital of Spain is Madrid.",
        21,
        8,
    ),
    (
        "non_ascii",
        "In algebraic geometry, affine space is written 𝔸 and projective space is written P.",
        8,
        8,
    ),
]


def post(path, body):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.time()
    try:
        with urllib.request.urlopen(req) as r:
            status, raw = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode()
    try:
        resp = json.loads(raw)
    except ValueError:
        resp = raw
    if isinstance(resp, dict) and "model" in resp:
        resp["model"] = MODEL_NAME
    ms = int(t * 1000)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ms // 1000)) + ".%03dZ" % (ms % 1000)
    return ts, status, resp


LINES = []


def emit(case, path, body, ts, status, resp):
    LINES.append({"ts": ts, "case": case, "path": path, "request": body, "status": status, "response": resp})


def observed_keys():
    """Keys seen on the forced cases' completion_probabilities entries and their top_logprobs."""
    entry, top = set(), set()
    for line in LINES:
        if line["case"].endswith("_forced"):
            for e in line["response"]["completion_probabilities"]:
                entry.update(e)
                for t in e.get("top_logprobs", []):
                    top.update(t)
    return sorted(entry), sorted(top)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


with urllib.request.urlopen(BASE + "/props") as r:
    build = json.loads(r.read())["build_info"]

for name, text, c, k in FORCED:
    tok_body = {"content": text, "add_special": True}
    ts, status, resp = post("/tokenize", tok_body)
    emit(f"{name}_tokenize", "/tokenize", tok_body, ts, status, resp)
    ids = resp["tokens"]
    if len(ids) < c + k:
        sys.exit(f"{name}: passage has {len(ids)} tokens < C+K={c + k}")
    scored = ids[c : c + k]
    body = {
        "prompt": ids[:c],
        "n_predict": k,
        "temperature": 0,
        "n_probs": 20,
        "grammar": "root ::= " + " ".join(f"<[{t}]>" for t in scored),
        "cache_prompt": False,
    }
    ts, status, resp = post("/completion", body)
    emit(f"{name}_forced", "/completion", body, ts, status, resp)
    if name == "ascii":
        # Log base: the same context with post_sampling_probs and a neutral
        # sampler chain returns linear probabilities (`prob`) for the
        # pre-sampling distribution, to compare with exp(logprob) of
        # ascii_forced's first entry.
        body = {
            "prompt": ids[:c],
            "n_predict": 1,
            "temperature": 1,
            "top_k": 0,
            "top_p": 1,
            "min_p": 0,
            "seed": 1,
            "n_probs": 20,
            "post_sampling_probs": True,
            "cache_prompt": False,
        }
        ts, status, resp = post("/completion", body)
        emit("ascii_log_base_check", "/completion", body, ts, status, resp)
    if name == "non_ascii":
        # Which position the merged entry for the split character belongs to:
        # the unconstrained next-token distribution after ids[0:C+3], the
        # prefix that ends just before the character's last token.
        body = {
            "prompt": ids[: c + 3],
            "n_predict": 1,
            "temperature": 0,
            "n_probs": 20,
            "cache_prompt": False,
        }
        ts, status, resp = post("/completion", body)
        emit("non_ascii_position_check", "/completion", body, ts, status, resp)

entry_keys, top_keys = observed_keys()
print(
    json.dumps(
        {
            "_meta": {
                "server": f"llama-server {build}, macOS arm64, Metal",
                "model": f"{os.path.basename(GGUF)} (a Qwen3.5-0.8B fine-tune, Q2_K); "
                f"the response field `model` (the GGUF path) is replaced with {MODEL_NAME}",
                "model_sha256": sha256(GGUF),
                "command": COMMAND,
                "script": "tests/fixtures/llama-server/capture-completion-forced.py",
                "line": "ts is the UTC time the request was sent; response is the parsed JSON body",
                "entry_keys": entry_keys,
                "top_logprobs_keys": top_keys,
                "cases": "<name>_tokenize is the /tokenize call for passage <name>; "
                "<name>_forced is the /completion call that forces ids[C:C+K] after ids[0:C]; "
                "ascii_log_base_check and non_ascii_position_check are unconstrained one-token "
                "requests used to check the log base and the position of the merged entry",
            }
        },
        ensure_ascii=False,
    )
)
for line in LINES:
    print(json.dumps(line, ensure_ascii=False))
