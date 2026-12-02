#!/usr/bin/env python3
"""
Evaluates GSM8K (20 stratified test problems) + Determinism Check (3 identical runs at temp=0)
at strict concurrency=1 (BS=1), and optionally runs AIME26 (10) + MMMU-Pro (20) with 16K token budget.
"""

from __future__ import annotations
import argparse
import json
import os
import pathlib
import re
import time
import httpx
from datasets import load_dataset


def extract_gsm8k_num(text: str) -> str:
    boxed = re.findall(r"\\boxed\{\s*([-+]?[0-9][0-9,]*\.?[0-9]*)\s*\}", text)
    if boxed:
        return boxed[-1].replace(",", "").rstrip(".")
    hashes = re.findall(r"####\s*([-+]?[0-9][0-9,]*\.?[0-9]*)", text)
    if hashes:
        return hashes[-1].replace(",", "").rstrip(".")
    nums = re.findall(r"[-+]?[0-9][0-9,]*\.?[0-9]*", text[-250:])
    return nums[-1].replace(",", "").rstrip(".") if nums else ""


def load_or_make_gsm8k(data_dir: pathlib.Path, n: int = 20) -> list[dict]:
    p = data_dir / "gsm8k_20.json"
    if p.exists():
        return json.loads(p.read_text())[:n]
    ds = load_dataset("openai/gsm8k", "main", split="test")
    step = max(1, len(ds) // n)
    items = []
    for i in range(0, len(ds), step):
        if len(items) >= n:
            break
        r = ds[i]
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        items.append({"id": f"gsm8k_{i}", "question": r["question"], "answer": gold})
    p.write_text(json.dumps(items, indent=2))
    return items


def run_gsm8k_and_determinism(url: str, model_name: str, tag: str, data_dir: pathlib.Path) -> dict:
    items = load_or_make_gsm8k(data_dir, 20)
    client = httpx.Client(timeout=300.0)

    # 1. Determinism probe: 3 identical greedy requests (short math/code)
    det_prompt = "Compute 37 * 43 step by step in 3 lines and put the final integer in \\boxed{N}."
    det_outputs = []
    for _ in range(3):
        r = client.post(
            f"{url}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": det_prompt}],
                "temperature": 0.0,
                "max_tokens": 512,
            },
        )
        r.raise_for_status()
        m = r.json()["choices"][0]["message"]
        det_outputs.append((m.get("reasoning_content") or "") + "\n" + (m.get("content") or ""))
    distinct_outputs = len(set(det_outputs))

    # 2. GSM8K 20 items at strict concurrency=1
    results = []
    for idx, it in enumerate(items):
        prompt = (
            "Solve this math problem and place the final numeric answer inside \\boxed{N}.\n\n"
            + it["question"]
        )
        t0 = time.perf_counter()
        r = client.post(
            f"{url}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 2048,
            },
        )
        dt = time.perf_counter() - t0
        r.raise_for_status()
        body = r.json()
        m = body["choices"][0]["message"]
        txt = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or "")
        pred = extract_gsm8k_num(txt)
        try:
            ok = abs(float(pred) - float(it["answer"])) < 1e-4
        except Exception:
            ok = pred == it["answer"]
        toks = body.get("usage", {}).get("completion_tokens", 0)
        results.append({
            "id": it["id"],
            "gold": it["answer"],
            "pred": pred,
            "correct": ok,
            "tok_s": round(toks / max(dt, 1e-6), 1),
        })
        print(f"[{tag} GSM8K {idx+1}/20] gold={it['answer']} pred={pred} ok={ok} ({toks/max(dt,1e-6):.1f} tok/s)", flush=True)

    acc = round(100.0 * sum(x["correct"] for x in results) / len(results), 2)
    mean_tps = round(sum(x["tok_s"] for x in results) / len(results), 1)
    out = {
        "tag": tag,
        "determinism_distinct_of_3": distinct_outputs,
        "gsm8k": {
            "n": len(results),
            "correct": sum(x["correct"] for x in results),
            "accuracy_pct": acc,
            "mean_decode_tok_s": mean_tps,
            "items": results,
        },
    }
    (data_dir / f"gsm8k_{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"=== {tag} GSM8K = {out['gsm8k']['correct']}/20 ({acc}%) @ {mean_tps} tok/s | distinct={distinct_outputs}/3 ===", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:31455")
    ap.add_argument("--model", default="MiniMaxAI/MiniMax-M3.1-Flash")
    ap.add_argument("--tag", required=False, default="new_megakernel_v2")
    ap.add_argument("--data-dir", default="/raid/local-htphan/eval_suite")
    args = ap.parse_args()
    d = pathlib.Path(args.data_dir)
    if args.prepare_only:
        load_or_make_gsm8k(d, 20)
        os._exit(0)
    run_gsm8k_and_determinism(args.url, args.model, args.tag, d)
    os._exit(0)
