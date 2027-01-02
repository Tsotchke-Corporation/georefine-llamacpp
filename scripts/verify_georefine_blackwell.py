#!/usr/bin/env python3
"""Blackwell verification & benchmark harness for GeoRefine E8 + LoRA + draft-mtp.

Implements:
  1. Exact GGUF SHA-256 provenance recording (model + optional LoRA).
  2. llama-bench sweep (pp512, pp4096, tg128) for base, fused LoRA, and unfused LoRA.
  3. 200-token deterministic parity smoke & KL < 0.01 check (fused vs unfused).
  4. Live B=1 llama-server --spec-type draft-mtp throughput + real acceptance rate
     (draft_n_accepted / draft_n), both base and with LoRA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def format_qwen3_chat(user_msg: str, thinking: bool = False) -> str:
    if thinking:
        return (
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
    return (
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


PROMPT_PARITY = format_qwen3_chat(
    "Explain in clear technical detail how low-rank adaptation interacts with "
    "lattice vector quantization during autoregressive transformer decoding, "
    "including memory bandwidth bounds and speculative multi-token verification."
)

PROMPTS_MTP = [
    format_qwen3_chat(
        "Write a clean Python implementation of a Fenwick tree (Binary Indexed Tree) "
        "supporting range-sum queries and point updates, followed by a brief proof of its "
        "O(log n) complexity."
    ),
    format_qwen3_chat(
        "Summarize the architectural differences between gated linear delta-net layers "
        "and full grouped-query softmax attention layers in hybrid long-context language models."
    ),
    format_qwen3_chat(
        "Prove that there are infinitely many prime numbers of the form 4k + 3, "
        "showing every step carefully.",
        thinking=True,
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], env: dict[str, str] | None = None) -> str:
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    proc = subprocess.run(cmd, env=full_env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def wait_server_ready(base_url: str, timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become ready at {base_url} within {timeout_s}s")


def post_completion(base_url: str, payload: dict[str, Any], timeout_s: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def start_server(
    server_bin: Path,
    model: Path,
    port: int,
    extra_args: list[str],
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
) -> tuple[subprocess.Popen[str], Any]:
    cmd = [
        str(server_bin),
        "-m", str(model),
        "-ngl", "999",
        "-c", "4096",
        "-np", "1",
        "-fa", "on",
        "--host", "127.0.0.1",
        "--port", str(port),
        *extra_args,
    ]
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    log_fh = log_path.open("w", encoding="utf-8") if log_path else subprocess.DEVNULL
    proc = subprocess.Popen(cmd, env=full_env, stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    return proc, log_fh


def stop_server(proc: subprocess.Popen[str], log_fh: Any) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
    finally:
        if log_fh not in (None, subprocess.DEVNULL):
            log_fh.close()


def extract_top_probs(entry: dict[str, Any]) -> dict[int, float]:
    out: dict[int, float] = {}
    items = entry.get("top_probs") or entry.get("probs") or []
    for item in items:
        tok_id = item.get("id")
        prob = item.get("prob")
        if tok_id is None:
            continue
        if prob is None and "logprob" in item:
            prob = math.exp(float(item["logprob"]))
        if prob is not None:
            out[int(tok_id)] = max(float(prob), 1e-12)
    return out


def compute_kl_between_runs(
    ref_probs: list[dict[str, Any]],
    cand_probs: list[dict[str, Any]],
) -> dict[str, Any]:
    n = min(len(ref_probs), len(cand_probs))
    if n == 0:
        raise RuntimeError("No completion_probabilities returned; cannot compute KL divergence.")

    exact_tok = 0
    kl_fwd_list: list[float] = []
    kl_rev_list: list[float] = []
    eps = 1e-7

    for i in range(n):
        r_id = ref_probs[i].get("id")
        c_id = cand_probs[i].get("id")
        if r_id is not None and r_id == c_id:
            exact_tok += 1

        p = extract_top_probs(ref_probs[i])
        q = extract_top_probs(cand_probs[i])
        if not p or not q:
            continue

        keys = set(p.keys()) | set(q.keys())
        p_rem = max(eps, 1.0 - sum(p.values()))
        q_rem = max(eps, 1.0 - sum(q.values()))
        p_miss = p_rem / max(1, len(keys) - len(p) + 1)
        q_miss = q_rem / max(1, len(keys) - len(q) + 1)

        p_norm = {k: p.get(k, p_miss) for k in keys}
        q_norm = {k: q.get(k, q_miss) for k in keys}
        ps = sum(p_norm.values())
        qs = sum(q_norm.values())

        kl_fwd = 0.0
        kl_rev = 0.0
        for k in keys:
            pk = p_norm[k] / ps
            qk = q_norm[k] / qs
            kl_fwd += pk * math.log(pk / qk)
            kl_rev += qk * math.log(qk / pk)
        kl_fwd_list.append(kl_fwd)
        kl_rev_list.append(kl_rev)

    return {
        "n_tokens_compared": n,
        "exact_token_matches": exact_tok,
        "exact_token_match_rate": exact_tok / n,
        "mean_kl_unfused_to_fused": sum(kl_fwd_list) / max(1, len(kl_fwd_list)),
        "max_kl_unfused_to_fused": max(kl_fwd_list) if kl_fwd_list else 0.0,
        "mean_kl_fused_to_unfused": sum(kl_rev_list) / max(1, len(kl_rev_list)),
        "max_kl_fused_to_unfused": max(kl_rev_list) if kl_rev_list else 0.0,
    }


def run_llama_bench(
    bench_bin: Path,
    model: Path,
    lora: Path | None,
    env: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    cmd = [
        str(bench_bin),
        "-m", str(model),
        "-ngl", "999",
        "-fa", "1",
        "-p", "512,4096",
        "-n", "128",
        "-r", "3",
        "-o", "json",
    ]
    if lora is not None:
        cmd.extend(["--lora", str(lora)])
    out = run_cmd(cmd, env=env)
    return json.loads(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Blackwell E8 + LoRA + draft-mtp verification harness")
    ap.add_argument("--build-dir", type=Path, required=True, help="CMake build directory containing bin/llama-bench and bin/llama-server")
    ap.add_argument("--model", type=Path, required=True, help="Path to Selenite-Qwen3.8-27B-Focal.gguf")
    ap.add_argument("--lora", type=Path, default=None, help="Optional path to LoRA GGUF")
    ap.add_argument("--out-dir", type=Path, default=Path(".scratch/blackwell_verify"), help="Output directory for logs and receipt JSON")
    ap.add_argument("--port", type=int, default=18089, help="Local port for llama-server runs")
    ap.add_argument("--draft-max", type=int, default=2, help="draft-mtp --draft-max setting (default: 2)")
    ap.add_argument("--kl-threshold", type=float, default=0.01, help="Fail-closed mean KL threshold (default: 0.01)")
    ap.add_argument("--n-parity-tokens", type=int, default=200, help="Tokens for fused vs unfused parity smoke (default: 200)")
    args = ap.parse_args()

    bench_bin = args.build_dir / "bin" / "llama-bench"
    server_bin = args.build_dir / "bin" / "llama-server"
    for p in (bench_bin, server_bin, args.model):
        if not p.exists():
            raise FileNotFoundError(f"Required path not found: {p}")
    if args.lora is not None and not args.lora.exists():
        raise FileNotFoundError(f"LoRA path not found: {args.lora}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"http://127.0.0.1:{args.port}"

    receipt: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": {
            "model_path": str(args.model.resolve()),
            "model_size_bytes": args.model.stat().st_size,
            "model_sha256": sha256_file(args.model),
            "lora_path": str(args.lora.resolve()) if args.lora else None,
            "lora_size_bytes": args.lora.stat().st_size if args.lora else None,
            "lora_sha256": sha256_file(args.lora) if args.lora else None,
        },
    }

    try:
        receipt["provenance"]["git_commit"] = run_cmd(["git", "rev-parse", "HEAD"]).strip()
    except Exception:
        receipt["provenance"]["git_commit"] = "unknown"

    try:
        receipt["provenance"]["gpu"] = run_cmd([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"
        ]).strip()
    except Exception:
        receipt["provenance"]["gpu"] = "unknown"

    print(f"[provenance] model sha256 = {receipt['provenance']['model_sha256']}")
    if args.lora:
        print(f"[provenance] lora  sha256 = {receipt['provenance']['lora_sha256']}")

    # 1. llama-bench suite (base E8; llama-bench has no --lora CLI flag, so LoRA
    #    fused vs unfused decode throughput is measured via llama-server below).
    print("[bench] running base E8 llama-bench...")
    receipt["bench_base"] = run_llama_bench(bench_bin, args.model, None)
    for row in receipt["bench_base"]:
        print(
            f"[bench:base] pp={row.get('n_prompt')} tg={row.get('n_gen')} "
            f"avg_ts={row.get('avg_ts', 0.0):.2f} +/- {row.get('stddev_ts', 0.0):.2f} tok/s"
        )

    def run_server_decode_bench(
        label: str, extra: list[str], env: dict[str, str] | None = None
    ) -> dict[str, Any]:
        print(f"[bench:{label}] measuring live B=1 decode via llama-server (3 repeats x 128 tok)...")
        proc_b, fh_b = start_server(
            server_bin, args.model, args.port, extra, env=env,
            log_path=args.out_dir / f"server_bench_{label}.log",
        )
        runs_b: list[dict[str, Any]] = []
        try:
            wait_server_ready(base_url)
            # Warmup
            post_completion(base_url, {
                "prompt": PROMPTS_MTP[0], "n_predict": 32, "temperature": 0.0,
                "seed": 1, "cache_prompt": False,
            })
            for rep in range(3):
                resp = post_completion(base_url, {
                    "prompt": PROMPTS_MTP[rep % len(PROMPTS_MTP)],
                    "n_predict": 128,
                    "temperature": 0.0,
                    "seed": 100 + rep,
                    "cache_prompt": False,
                })
                tm = resp.get("timings", {})
                runs_b.append({
                    "rep": rep,
                    "prompt_n": int(tm.get("prompt_n") or 0),
                    "prompt_per_second": float(tm.get("prompt_per_second") or 0.0),
                    "predicted_n": int(tm.get("predicted_n") or 0),
                    "predicted_per_second": float(tm.get("predicted_per_second") or 0.0),
                })
        finally:
            stop_server(proc_b, fh_b)
        avg_tg = sum(r["predicted_per_second"] for r in runs_b) / max(1, len(runs_b))
        avg_pp = sum(r["prompt_per_second"] for r in runs_b) / max(1, len(runs_b))
        print(f"[bench:{label}] avg tg128 = {avg_tg:.2f} tok/s | avg pp = {avg_pp:.2f} tok/s")
        return {"avg_tg_tok_per_s": avg_tg, "avg_pp_tok_per_s": avg_pp, "runs": runs_b}

    receipt["bench_server_base"] = run_server_decode_bench("server_base", [])
    if args.lora is not None:
        receipt["bench_lora_fused"] = run_server_decode_bench(
            "lora_fused", ["--lora", str(args.lora)]
        )
        receipt["bench_lora_unfused"] = run_server_decode_bench(
            "lora_unfused", ["--lora", str(args.lora)], env={"GGML_CUDA_NO_LORA_FUSION": "1"}
        )

    # 2. 200-token deterministic parity smoke & KL < 0.01 check (fused vs unfused)
    parity_args = ["--lora", str(args.lora)] if args.lora else []
    comp_payload = {
        "prompt": PROMPT_PARITY,
        "n_predict": args.n_parity_tokens,
        "temperature": 0.0,
        "seed": 42,
        "n_probs": 20,
        "cache_prompt": False,
    }

    print(f"[parity] launching unfused server ({args.n_parity_tokens} tokens)...")
    proc, fh = start_server(
        server_bin, args.model, args.port, parity_args,
        env={"GGML_CUDA_DISABLE_FUSION": "1", "GGML_CUDA_NO_LORA_FUSION": "1"},
        log_path=args.out_dir / "server_parity_unfused.log",
    )
    try:
        wait_server_ready(base_url)
        res_unfused = post_completion(base_url, comp_payload)
    finally:
        stop_server(proc, fh)

    print(f"[parity] launching fused server ({args.n_parity_tokens} tokens)...")
    proc, fh = start_server(
        server_bin, args.model, args.port, parity_args,
        log_path=args.out_dir / "server_parity_fused.log",
    )
    try:
        wait_server_ready(base_url)
        res_fused = post_completion(base_url, comp_payload)
    finally:
        stop_server(proc, fh)

    kl_stats = compute_kl_between_runs(
        res_unfused.get("completion_probabilities", []),
        res_fused.get("completion_probabilities", []),
    )
    min_required_tokens = min(100, args.n_parity_tokens)
    kl_stats["kl_threshold"] = args.kl_threshold
    kl_stats["min_required_tokens"] = min_required_tokens
    kl_stats["pass"] = (
        kl_stats["n_tokens_compared"] >= min_required_tokens
        and kl_stats["mean_kl_unfused_to_fused"] < args.kl_threshold
        and kl_stats["mean_kl_fused_to_unfused"] < args.kl_threshold
    )
    receipt["parity_smoke_200tok"] = kl_stats
    print(
        f"[parity] match={kl_stats['exact_token_matches']}/{kl_stats['n_tokens_compared']} "
        f"mean_KL(unfused||fused)={kl_stats['mean_kl_unfused_to_fused']:.6f} "
        f"mean_KL(fused||unfused)={kl_stats['mean_kl_fused_to_unfused']:.6f} "
        f"pass={kl_stats['pass']}"
    )

    # 3. Live B=1 draft-mtp benchmark (base, and with LoRA if supplied)
    def run_mtp_suite(label: str, extra: list[str], draft_max: int) -> dict[str, Any]:
        print(f"[mtp:{label}] launching llama-server --spec-type draft-mtp --spec-draft-n-max {draft_max}...")
        proc_m, fh_m = start_server(
            server_bin, args.model, args.port,
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_max), *extra],
            log_path=args.out_dir / f"server_mtp_{label}.log",
        )
        runs: list[dict[str, Any]] = []
        tot_draft_n = 0
        tot_draft_acc = 0
        tot_pred_n = 0
        tot_pred_ms = 0.0
        try:
            wait_server_ready(base_url)
            for idx, prompt in enumerate(PROMPTS_MTP):
                resp = post_completion(base_url, {
                    "prompt": prompt,
                    "n_predict": 256,
                    "temperature": 0.0,
                    "seed": 42 + idx,
                    "cache_prompt": False,
                })
                timings = resp.get("timings", {})
                draft_n = int(timings.get("draft_n") or 0)
                draft_acc = int(timings.get("draft_n_accepted") or 0)
                pred_n = int(timings.get("predicted_n") or 0)
                pred_ms = float(timings.get("predicted_ms") or 0.0)
                pred_tps = float(timings.get("predicted_per_second") or 0.0)
                tot_draft_n += draft_n
                tot_draft_acc += draft_acc
                tot_pred_n += pred_n
                tot_pred_ms += pred_ms
                runs.append({
                    "prompt_idx": idx,
                    "predicted_n": pred_n,
                    "predicted_per_second": pred_tps,
                    "draft_n": draft_n,
                    "draft_n_accepted": draft_acc,
                    "acceptance_rate": (draft_acc / draft_n) if draft_n > 0 else None,
                })
        finally:
            stop_server(proc_m, fh_m)

        agg_tps = (1000.0 * tot_pred_n / tot_pred_ms) if tot_pred_ms > 0 else 0.0
        agg_acc = (tot_draft_acc / tot_draft_n) if tot_draft_n > 0 else None
        print(
            f"[mtp:{label}] live B=1 = {agg_tps:.2f} tok/s | "
            f"draft_n_accepted/draft_n = {tot_draft_acc}/{tot_draft_n} "
            f"({f'{100.0 * agg_acc:.2f}%' if agg_acc is not None else 'n/a'})"
        )
        return {
            "draft_max": draft_max,
            "aggregate_tok_per_s": agg_tps,
            "draft_n": tot_draft_n,
            "draft_n_accepted": tot_draft_acc,
            "acceptance_rate": agg_acc,
            "runs": runs,
        }

    if args.draft_max != 1:
        receipt["mtp_base_d1"] = run_mtp_suite("base_d1", [], 1)
    receipt["mtp_base"] = run_mtp_suite("base", [], args.draft_max)
    if args.lora is not None:
        receipt["mtp_lora"] = run_mtp_suite("lora", ["--lora", str(args.lora)], args.draft_max)

    out_json = args.out_dir / "blackwell_verify_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[done] receipt written to {out_json}")

    if not kl_stats["pass"]:
        print(
            f"FAIL: KL divergence exceeded threshold {args.kl_threshold}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
