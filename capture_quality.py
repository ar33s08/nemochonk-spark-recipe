#!/usr/bin/env python3
"""Capture deterministic baseline/FP8 responses from NemoChonk for quality gate."""
import json, sys, time, urllib.request, urllib.error, os

URL = os.environ.get("QK_URL", "http://127.0.0.1:8888/v1/chat/completions")
MODEL = "NemoChonk-Nano-95B-A7B-Preview"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/areesm/nemochonk-spark/golden.json"

PROMPTS = [
    ("short_explain", "In two sentences, explain why memory bandwidth limits LLM decode speed on a single GPU."),
    ("code_merge", "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals. Return only the code."),
    ("math_fraction", "A batch has 17 defective parts out of 250. If 3 more parts are inspected and 1 is defective, what fraction of all inspected parts are defective? Give the exact fraction and the percentage rounded to one decimal place."),
    ("needle_soft", "A warehouse keeps exactly 41 blue crates on shelf 7. Then 9 crates are moved from shelf 3 to shelf 7, and 14 are removed from shelf 7. How many blue crates are on shelf 7 now? Show the arithmetic briefly."),
]

def one(prompt):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 200,
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    ch = d["choices"][0]
    msg = ch.get("message", {})
    return {
        "prompt": prompt,
        "content": msg.get("content"),
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": d.get("usage", {}).get("completion_tokens"),
        "elapsed_s": round(dt, 3),
    }

results = {}
for name, p in PROMPTS:
    try:
        results[name] = one(p)
        print(name, "ok", results[name]["finish_reason"], results[name]["completion_tokens"], "tok", results[name]["elapsed_s"], "s")
    except Exception as e:
        results[name] = {"error": repr(e)}
        print(name, "ERROR", repr(e))

with open(OUT, "w") as f:
    json.dump(results, f, indent=2)
print("wrote", OUT)
