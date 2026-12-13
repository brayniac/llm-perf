"""Write klmath-crosscheck.json: one position's input and slipway's
`harness/kl-tf/klmath.py` `position_kl` result on it.

Usage (from the llm-perf repository root, with klmath.py exported from
brayniac/slipway into KLMATH_DIR):

    git -C <slipway> show origin/master:harness/kl-tf/klmath.py > KLMATH_DIR/klmath.py
    python3.13 -I tests/fixtures/kl-divergence/klmath-crosscheck.py KLMATH_DIR \
        > tests/fixtures/kl-divergence/klmath-crosscheck.json

The input is passage 0, position 0 of forced-baseline.jsonl (P, ascii_forced
entry 0 from llama-server) and forced-candidate.jsonl (Q). Both have 20
entries keyed by token id, and Q's remainder 1 - sum(Q) is at least 1e-4.
"""
import json
import math
import os
import platform
import sys

sys.path.insert(0, sys.argv[1])
import klmath  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def position0(name):
    with open(os.path.join(HERE, name)) as f:
        rec = json.loads(f.readline())
    return rec["tokens"][0]["top_logprobs"]


p_top = position0("forced-baseline.jsonl")
q_top = position0("forced-candidate.jsonl")
assert len(p_top) == 20 and len(q_top) == 20
q_rem = 1.0 - sum(math.exp(t["logprob"]) for t in q_top)
assert q_rem >= 1e-4, q_rem

# position_kl takes dicts in response order, keyed by token id.
kl, censored, cmass = klmath.position_kl(
    {t["id"]: t["logprob"] for t in p_top},
    {t["id"]: t["logprob"] for t in q_top},
)

json.dump(
    {
        "python": f"{platform.python_implementation()} {platform.python_version()}",
        "command": "python3.13 -I tests/fixtures/kl-divergence/klmath-crosscheck.py KLMATH_DIR",
        "klmath": "brayniac/slipway harness/kl-tf/klmath.py at 1b17e2c7f5ec91e0350fbabdf9484c7d2fe63dfb",
        "q_rem": q_rem,
        "p_top": p_top,
        "q_top": q_top,
        "expected": {"kl": kl, "censored": censored, "censored_mass": cmass},
    },
    sys.stdout,
    indent=1,
)
sys.stdout.write("\n")
