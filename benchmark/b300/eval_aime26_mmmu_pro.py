#!/usr/bin/env python3
"""
End-to-End Live Accuracy Evaluator on AIME26 and MMMU-Pro at Concurrency=1 (BS=1).
Runs strictly sequentially (concurrency=1) when testing the Megakernel so 100% of
decoded tokens execute inside the live BS=1 megakernel + speculative verifier!
"""

from __future__ import annotations
import argparse
import ast
import base64
import io
import json
import os
import pathlib
import re
import time
import httpx
from datasets import load_dataset


def prepare_datasets(data_dir: pathlib.Path, n_aime: int, n_mmmu: int) -> tuple[list[dict], list[dict]]:
    data_dir.mkdir(parents=True, exist_ok=True)
    aime_path = data_dir / "aime26_30.json"
    mmmu_path = data_dir / "mmmu_pro_stratified.json"

    if not aime_path.exists():
        ds_aime = load_dataset("math-ai/aime26", split="test")
        rows = [{"id": str(r["id"]), "problem": r["problem"], "answer": str(r["answer"]).strip()} for r in ds_aime]
        aime_path.write_text(json.dumps(rows, indent=2))
    else:
        rows = json.loads(aime_path.read_text())

    if not mmmu_path.exists():
        mmmu_items = []
        n_std = (n_mmmu + 1) // 2
        n_vis = n_mmmu - n_std
        for cfg_name, count in [("standard (10 options)", max(20, n_std)), ("vision", max(20, n_vis))]:
            ds = load_dataset("MMMU/MMMU_Pro", cfg_name, split="test")
            step = max(1, len(ds) // count)
            for idx in range(0, len(ds), step):
                if sum(1 for x in mmmu_items if x["subset"] == cfg_name) >= count:
                    break
                r = ds[idx]
                imgs = []
                for k in ["image", "image_1", "image_2", "image_3"]:
                    im = r.get(k)
                    if im is not None:
                        buf = io.BytesIO()
                        im.convert("RGB").save(buf, format="PNG")
                        imgs.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                opts = r.get("options", "")
                if isinstance(opts, str) and opts.startswith("["):
                    try:
                        opts = ast.literal_eval(opts)
                    except Exception:
                        pass
                mmmu_items.append({
                    "id": f"{cfg_name}::{r['id']}",
                    "subset": cfg_name,
                    "subject": str(r.get("subject", "")),
                    "question": str(r.get("question", "")),
                    "options": opts,
                    "answer": str(r["answer"]).strip().upper(),
                    "images_b64": imgs,
                })
        mmmu_path.write_text(json.dumps(mmmu_items))
    else:
        mmmu_items = json.loads(mmmu_path.read_text())

    # Stratified slice of MMMU-Pro: half standard (10 options), half vision
    std_all = [x for x in mmmu_items if x["subset"] == "standard (10 options)"][: (n_mmmu + 1) // 2]
    vis_all = [x for x in mmmu_items if x["subset"] == "vision"][: n_mmmu // 2]
    return rows[:n_aime], (std_all + vis_all)


def extract_aime_int(text: str) -> str:
    # Look for last \boxed{...} first
    boxed = re.findall(r"\\boxed\{\s*([0-9]{1,4})\s*\}", text)
    if boxed:
        return str(int(boxed[-1]))
    ans_pat = re.findall(r"(?:final answer|answer is)[:\s\*\$]*([0-9]{1,3})\b", text, flags=re.IGNORECASE)
    if ans_pat:
        return str(int(ans_pat[-1]))
    nums = re.findall(r"\b([0-9]{1,3})\b", text[-300:])
    return str(int(nums[-1])) if nums else ""


def extract_mc_letter(text: str) -> str:
    boxed = re.findall(r"\\boxed\{\s*\(?([A-J])\)?\s*\}", text, flags=re.IGNORECASE)
    if boxed:
        return boxed[-1].upper()
    pat = re.findall(r"(?:answer is|answer:|option)\s*\(?([A-J])\)?(?:\b|\))", text, flags=re.IGNORECASE)
    if pat:
        return pat[-1].upper()
    tail = re.findall(r"\b([A-J])\b", text[-160:])
    return tail[-1].upper() if tail else ""


def evaluate_server(url: str, model_name: str, tag: str, data_dir: pathlib.Path, n_aime: int, n_mmmu: int) -> dict:
    aime_items, mmmu_items = prepare_datasets(data_dir, n_aime, n_mmmu)
    client = httpx.Client(timeout=300.0)

    aime_results = []
    for idx, item in enumerate(aime_items):
        prompt = (
            "Solve the following AIME 2026 math problem. Put your final integer answer (from 0 to 999) "
            "inside \\boxed{N}.\n\n" + item["problem"]
        )
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 12288,
        }
        t0 = time.perf_counter()
        resp = client.post(f"{url}/v1/chat/completions", json=payload)
        dt = time.perf_counter() - t0
        resp.raise_for_status()
        body = resp.json()
        msg = body["choices"][0]["message"]
        full_txt = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
        pred = extract_aime_int(full_txt)
        gold = str(int(item["answer"]))
        ok = pred == gold
        comp_toks = body.get("usage", {}).get("completion_tokens", 0)
        aime_results.append({
            "id": item["id"],
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "latency_s": round(dt, 3),
            "completion_tokens": comp_toks,
            "tok_s": round(comp_toks / dt, 1) if dt > 0 else 0.0,
        })
        print(f"[{tag} AIME26 {idx+1}/{len(aime_items)}] id={item['id']} gold={gold} pred={pred} ok={ok} ({comp_toks} tok in {dt:.2f}s = {comp_toks/max(dt,1e-6):.1f} tok/s)", flush=True)

    mmmu_results = []
    letters = "ABCDEFGHIJ"
    for idx, item in enumerate(mmmu_items):
        content_parts = []
        for b64 in item["images_b64"]:
            content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        if item["subset"] == "vision":
            q_text = (
                "Read the multiple-choice exam question shown in the image carefully. "
                "Briefly reason step by step, then end with your final choice letter (A through J) inside \\boxed{X}."
            )
        else:
            opts = item["options"]
            if isinstance(opts, list):
                opt_str = "\n".join(f"({letters[i]}) {o}" for i, o in enumerate(opts[:10]))
            else:
                opt_str = str(opts)
            q_text = (
                f"Subject: {item['subject']}\nQuestion: {item['question']}\n\nOptions:\n{opt_str}\n\n"
                "Briefly reason step by step, then end with your final choice letter (A through J) inside \\boxed{X}."
            )
        content_parts.append({"type": "text", "text": q_text})

        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.0,
            "max_tokens": 4096,
        }
        t0 = time.perf_counter()
        resp = client.post(f"{url}/v1/chat/completions", json=payload)
        dt = time.perf_counter() - t0
        resp.raise_for_status()
        body = resp.json()
        msg = body["choices"][0]["message"]
        full_txt = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
        pred = extract_mc_letter(full_txt)
        gold = item["answer"].strip().upper()
        ok = pred == gold
        comp_toks = body.get("usage", {}).get("completion_tokens", 0)
        mmmu_results.append({
            "id": item["id"],
            "subset": item["subset"],
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "latency_s": round(dt, 3),
            "completion_tokens": comp_toks,
            "tok_s": round(comp_toks / dt, 1) if dt > 0 else 0.0,
        })
        print(f"[{tag} MMMU-Pro {idx+1}/{len(mmmu_items)}] {item['subset'][:6]} gold={gold} pred={pred} ok={ok} ({comp_toks} tok in {dt:.2f}s = {comp_toks/max(dt,1e-6):.1f} tok/s)", flush=True)

    aime_acc = 100.0 * sum(x["correct"] for x in aime_results) / max(1, len(aime_results))
    mmmu_acc = 100.0 * sum(x["correct"] for x in mmmu_results) / max(1, len(mmmu_results))
    std_sub = [x for x in mmmu_results if x["subset"] == "standard (10 options)"]
    vis_sub = [x for x in mmmu_results if x["subset"] == "vision"]

    out = {
        "tag": tag,
        "aime26": {
            "n": len(aime_results),
            "correct": sum(x["correct"] for x in aime_results),
            "accuracy_pct": round(aime_acc, 2),
            "mean_decode_tok_s": round(sum(x["tok_s"] for x in aime_results) / max(1, len(aime_results)), 1),
            "items": aime_results,
        },
        "mmmu_pro": {
            "n": len(mmmu_results),
            "correct": sum(x["correct"] for x in mmmu_results),
            "accuracy_pct": round(mmmu_acc, 2),
            "standard_10opt_accuracy_pct": round(100.0 * sum(x["correct"] for x in std_sub) / max(1, len(std_sub)), 2),
            "vision_accuracy_pct": round(100.0 * sum(x["correct"] for x in vis_sub) / max(1, len(vis_sub)), 2),
            "mean_decode_tok_s": round(sum(x["tok_s"] for x in mmmu_results) / max(1, len(mmmu_results)), 1),
            "items": mmmu_results,
        },
    }
    out_file = data_dir / f"eval_{tag}.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"=== {tag} SUMMARY: AIME26 = {out['aime26']['correct']}/{out['aime26']['n']} ({out['aime26']['accuracy_pct']}%) | MMMU-Pro = {out['mmmu_pro']['correct']}/{out['mmmu_pro']['n']} ({out['mmmu_pro']['accuracy_pct']}%) ===", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--url", default="http://127.0.0.1:31455")
    p.add_argument("--model", default="MiniMaxAI/MiniMax-M3.1-Flash")
    p.add_argument("--tag", default="megakernel_lowlat")
    p.add_argument("--data-dir", default="/raid/local-htphan/eval_suite")
    p.add_argument("--n-aime", type=int, default=15)
    p.add_argument("--n-mmmu", type=int, default=30)
    args = p.parse_args()

    data_dir = pathlib.Path(args.data_dir)
    if args.prepare_only:
        a, m = prepare_datasets(data_dir, args.n_aime, args.n_mmmu)
        print(f"Prepared {len(a)} AIME26 and {len(m)} MMMU-Pro items in {data_dir}")
        os._exit(0)

    evaluate_server(args.url, args.model, args.tag, data_dir, args.n_aime, args.n_mmmu)
    os._exit(0)


if __name__ == "__main__":
    main()
