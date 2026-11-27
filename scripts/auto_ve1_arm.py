#!/usr/bin/env python3
"""Gated automatic Stage 2 arm-motion progression for VE1 B2 + ROKAE AR5.

Runs fixed 250-iteration chunks and promotes across:
    arm-mid25 -> arm-full25 -> arm-full50 -> arm-full75
only when EVERY deterministic 200 Hz gate passes across multiple seeds in both
HOLD and MOVE modes (chassis flatness, 1-2-1-2 gait rhythm, 0 resets, 5-DOF arm
discipline, TCP accuracy, and active sine-sweep gain/phase tracking).

Resumable across interruptions via outputs/ve1_auto_arm_v1/state.json.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = ROOT / "logs/rsl_rl/b2_ar5_ve1_staged_amp"
DEFAULT_OUT = ROOT / "outputs/ve1_auto_arm_v1"
DEFAULT_SEED_CKPT = LOG_ROOT / "2026-11-26_20-02-12_ve1_arm_small25_v3/model_1499.pt"
DEFAULT_SEED_SHA = "769df21398161ce457200115ed3d7d0deeea8af1d169956d881724fd1753cf57"
DEFAULT_STAGES = ("arm-mid25", "arm-full25", "arm-full50", "arm-full75")
PYTHON_BIN = "/home/dong/anaconda3/envs/env_isaaclab/bin/python"
MODEL_RE = re.compile(r"^model_(\d+)\.pt$")


def dump_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_checkpoint(run_dir: Path) -> Path:
    candidates: list[tuple[int, Path]] = []
    for p in run_dir.iterdir():
        m = MODEL_RE.match(p.name)
        if m:
            candidates.append((int(m.group(1)), p))
    if not candidates:
        raise FileNotFoundError(f"No model_*.pt checkpoints found in {run_dir}")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def run_gate(
    *,
    stage: str,
    checkpoint: Path,
    verdict_path: Path,
    seeds: str,
    duration: float,
    require_move_phasor: bool | None,
) -> tuple[bool, dict]:
    cmd = [
        PYTHON_BIN,
        "-B",
        str(ROOT / "scripts/diagnostics/eval_ve1_gate.py"),
        "--stage",
        stage,
        "--checkpoint",
        str(checkpoint),
        "--modes",
        "hold,move",
        "--seeds",
        seeds,
        "--duration",
        str(duration),
        "--output-json",
        str(verdict_path),
        "--kit_args=--/persistent/isaac/asset_root/cloud=/home/dong/isaacsim_assets/Assets/Isaac/4.5",
    ]
    if require_move_phasor is True:
        cmd.append("--require-move-phasor")
    elif require_move_phasor is False:
        cmd.append("--no-require-move-phasor")

    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"eval_ve1_gate.py failed unexpectedly with exit code {proc.returncode}")
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    return bool(verdict["passed"]), verdict


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed-ckpt", type=Path, default=DEFAULT_SEED_CKPT, help="Reviewed arm-small25 baseline checkpoint.")
    ap.add_argument("--seed-sha", type=str, default=DEFAULT_SEED_SHA, help="Expected SHA256 of baseline (empty to skip).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="State and verdict output directory.")
    ap.add_argument("--stages", type=str, default=",".join(DEFAULT_STAGES), help="Comma-separated VE1 stage ladder.")
    ap.add_argument("--chunk-iters", type=int, default=250, help="Iterations per gated training chunk (default 250).")
    ap.add_argument("--max-chunks", type=int, default=6, help="Max chunks per stage before pausing for review.")
    ap.add_argument("--lr", type=float, default=3.0e-5, help="Fixed PPO learning rate for Stage 2 progression.")
    ap.add_argument("--seeds", type=str, default="42,43", help="Evaluation seeds for gate checks.")
    ap.add_argument("--eval-duration", type=float, default=20.0, help="Rollout duration per gate check (s).")
    ap.add_argument("--check-only", action="store_true", help="Only verify the baseline checkpoint gate and exit.")
    return ap.parse_args()


def _verdict_health(verdict: dict) -> tuple[int, int, float, bool]:
    """Return (passed_rollouts, total_failed_checks, max_err_p50_mm, catastrophic)."""
    rollouts = verdict.get("rollouts", [])
    n_pass = sum(1 for r in rollouts if r.get("pass"))
    n_fail_checks = sum(len(r.get("failed_checks", [])) for r in rollouts)
    errs = [float(r["metrics"].get("tcp_err_p50_mm", 999.0)) for r in rollouts]
    resets = sum(int(r["metrics"].get("resets", 0)) for r in rollouts)
    max_err = max(errs) if errs else 999.0
    catastrophic = (resets > 0) or (max_err > 35.0)
    return n_pass, n_fail_checks, max_err, catastrophic


def main() -> int:
    args = parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    seed_ckpt = args.seed_ckpt.resolve()
    if not seed_ckpt.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {seed_ckpt}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (out_dir / "lock").open("a", encoding="utf-8")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    state_path = out_dir / "state.json"
    best_path = out_dir / "best_checkpoints.json"

    if args.check_only or not state_path.exists():
        actual_sha = sha256_file(seed_ckpt)
        if args.seed_sha and actual_sha != args.seed_sha:
            raise ValueError(f"Baseline SHA256 mismatch: expected {args.seed_sha}, got {actual_sha}")
        print(f"[AUTO-VE1] Verifying baseline gate on {seed_ckpt.name} ...", flush=True)
        ok, verdict = run_gate(
            stage="arm-small25",
            checkpoint=seed_ckpt,
            verdict_path=out_dir / "baseline_verdict.json",
            seeds=args.seeds,
            duration=args.eval_duration,
            require_move_phasor=False,
        )
        print(f"[AUTO-VE1] Baseline arm-small25 gate: {'PASS' if ok else 'FAIL'} ({out_dir / 'baseline_verdict.json'})", flush=True)
        if not ok:
            return 2
        if args.check_only:
            return 0
        dump_json(
            state_path,
            {
                "stages": stages,
                "level": 0,
                "chunk": 0,
                "source": str(seed_ckpt),
                "sha256": actual_sha,
                "history": [],
            },
        )
        dump_json(best_path, {"arm-small25": {"checkpoint": str(seed_ckpt), "sha256": actual_sha}})

    while True:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        stages = state["stages"]
        level = int(state["level"])
        chunk = int(state["chunk"])
        if level >= len(stages):
            print(f"[AUTO-VE1] ALL STAGES PASSED! Best checkpoints saved in {best_path}", flush=True)
            return 0
        if chunk >= args.max_chunks:
            print(
                f"[AUTO-VE1] PAUSED: stage '{stages[level]}' did not pass after {chunk} chunks "
                f"({chunk * args.chunk_iters} iters). Inspect {state_path} before continuing.",
                flush=True,
            )
            return 3

        stage = stages[level]
        src_ckpt = Path(state["source"])
        if sha256_file(src_ckpt) != state["sha256"]:
            raise ValueError(f"Source checkpoint changed unexpectedly: {src_ckpt}")

        tag = f"auto_{stage.replace('-', '_')}_c{chunk + 1}_{uuid.uuid4().hex[:8]}"
        chunk_dir = out_dir / tag
        chunk_dir.mkdir(parents=True, exist_ok=True)
        force_transfer = bool(state.get("force_transfer", False))
        resume = (chunk > 0) and (not force_transfer)
        effective_lr = float(state.get("effective_lr", args.lr))
        load_flags = (
            ["--resume", "--load_run", src_ckpt.parent.name, "--checkpoint", src_ckpt.name]
            if resume
            else ["--ve1-from", str(src_ckpt)]
        )
        train_cmd = [
            "bash",
            str(ROOT / "scripts/train_ve1.sh"),
            stage,
            *load_flags,
            "--run_name",
            tag,
            "--max_iterations",
            str(args.chunk_iters),
            f"agent.algorithm.learning_rate={effective_lr}",
        ]
        print(
            f"\n[AUTO-VE1] === Stage {level + 1}/{len(stages)}: {stage} | chunk {chunk + 1}/{args.max_chunks} "
            f"({'resume' if resume else 'transfer'} lr={effective_lr:.1e} from {src_ckpt.parent.name}/{src_ckpt.name}) ===",
            flush=True,
        )
        t0 = time.time()
        train_log = chunk_dir / "train_stdout.log"
        with train_log.open("w", encoding="utf-8") as log_f:
            subprocess.run(train_cmd, cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT, check=True)
        elapsed_min = (time.time() - t0) / 60.0

        matches = sorted(p for p in LOG_ROOT.glob(f"*_{tag}") if p.is_dir())
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 run directory for {tag}, found {matches}")
        run_dir = matches[0]
        candidate = latest_checkpoint(run_dir)
        cand_sha = sha256_file(candidate)
        print(
            f"[AUTO-VE1] Chunk finished in {elapsed_min:.1f} min -> evaluating {run_dir.name}/{candidate.name} ...",
            flush=True,
        )

        verdict_path = chunk_dir / "verdict.json"
        ok, verdict = run_gate(
            stage=stage,
            checkpoint=candidate,
            verdict_path=verdict_path,
            seeds=args.seeds,
            duration=args.eval_duration,
            require_move_phasor=True,
        )

        n_pass, n_fail_checks, max_err, catastrophic = _verdict_health(verdict)
        prev_best_fails = state.get("stage_best_fails")
        regressed = catastrophic or (prev_best_fails is not None and n_fail_checks >= int(prev_best_fails) + 4)

        entry = {
            "stage": stage,
            "chunk": chunk + 1,
            "run_dir": str(run_dir),
            "checkpoint": str(candidate),
            "sha256": cand_sha,
            "lr": effective_lr,
            "elapsed_min": round(elapsed_min, 2),
            "passed": ok,
            "rolled_back": bool((not ok) and regressed),
            "verdict": str(verdict_path),
        }
        state["history"].append(entry)
        if ok:
            state["source"] = str(candidate)
            state["sha256"] = cand_sha
            state["level"] = level + 1
            state["chunk"] = 0
            state.pop("force_transfer", None)
            state.pop("effective_lr", None)
            state.pop("stage_best_fails", None)
            best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}
            best[stage] = {"checkpoint": str(candidate), "sha256": cand_sha, "verdict": str(verdict_path)}
            dump_json(best_path, best)
            print(f"[AUTO-VE1] {stage} chunk {chunk + 1}: PASS -> PROMOTING to next stage!", flush=True)
        elif regressed:
            next_lr = max(1.0e-5, effective_lr * 0.5)
            state["chunk"] = chunk + 1
            state["force_transfer"] = True
            state["effective_lr"] = next_lr
            print(
                f"[AUTO-VE1] {stage} chunk {chunk + 1}: COLLAPSE/REGRESSION DETECTED "
                f"(fail_checks={n_fail_checks}, max_err={max_err:.1f}mm) -> ROLLING BACK to "
                f"{src_ckpt.parent.name}/{src_ckpt.name} with lr={next_lr:.1e}!",
                flush=True,
            )
        else:
            state["source"] = str(candidate)
            state["sha256"] = cand_sha
            state["chunk"] = chunk + 1
            state["force_transfer"] = False
            if prev_best_fails is None or n_fail_checks <= int(prev_best_fails):
                state["stage_best_fails"] = n_fail_checks
            failed_summary = [
                f"seed{r['metrics']['seed']}/{r['metrics']['mode']}:{','.join(r['failed_checks'])}"
                for r in verdict["rollouts"]
                if not r["pass"]
            ]
            print(
                f"[AUTO-VE1] {stage} chunk {chunk + 1}: FAIL -> STAYING on {stage} ({'; '.join(failed_summary)})",
                flush=True,
            )
        dump_json(state_path, state)


if __name__ == "__main__":
    raise SystemExit(main())
