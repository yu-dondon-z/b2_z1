"""Run independent CPU/MuJoCo trials. A protection stop counts as a result."""
import argparse
import os
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from study import HERE, HEIGHT, SRC, TRIALS, OUT, B, EXPECTED, digest, read, folder, jobs


def finished(job):
    path = folder(job)
    f = path / "experiment.json"
    if not f.is_file():
        return False
    meta = read(f)
    assert meta["simulation_only"] and meta["live_entry_available"] is False
    assert meta["actor"] == EXPECTED and meta["weights"] == "trim1", path
    assert (meta["experiment"], meta["scene"], meta["index"], meta["offset_mm"],
            meta["group"], meta["auxiliary"], int(meta["new_roads"])) == job, path
    for k, v in meta["entry_code"].items():
        assert digest(HERE / k) == v, (k, path)
    for k, v in meta["code"].items():
        src = next(p / k for p in (HEIGHT, SRC, B) if (p / k).is_file())
        assert digest(src) == v, (k, path)
    for name in ("registration.json", "rim.json", "inputs.json", "rear.json"):
        assert (path / name).is_file(), path
        trace = (path / name).read_text().lower()
        if any(w in trace for w in ("cuda out of memory", "cudnn_status", "cuda error",
                                    "device-side assert", "cublas_status", "bad_alloc")):
            raise RuntimeError(f"Inference resource failure in {path/name}. Invalidate and rerun.")
    if job[4].startswith("transfer_"):
        assert (path / "transfer.json").is_file()
    if job[4].startswith("attack_"):
        assert (path/"disturbance.json").is_file()
    if job[4].startswith("reserved_lag"):
        assert (path/"guard.json").is_file()
    if job[0]=="bend4":
        assert meta["entry_code"]["near_strip.py"]==digest(HERE/"near_strip.py")
        assert (path/"lower.json").is_file()
    assert (path / "summary.json").exists() or (job[5].startswith("fault_") and (path / "error.txt").exists()), path
    return True


def run(job):
    p = folder(job)
    log = OUT / "logs" / ("_".join(map(str, job)) + ".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    if finished(job):
        return "existing"
    if p.exists():
        raise RuntimeError(f"Found incomplete run {p}. Inspect and archive before retrying.")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               R5S_CONTACTS="1", PYTHONDONTWRITEBYTECODE="1", LP_NUM_THREADS="2")
    for attempt in range(2):
        with log.open("w") as f:
            result = subprocess.run([sys.executable, "-u", str(HERE / "rollout.py"), *map(str, job)],
                                    cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
        if (attempt or result.returncode==0 or p.exists()
                or "getCount is non-monotonic" not in log.read_text()):
            break
        # PyTorch can abort in ApproximateClock during import, before starting
        # a trial. Retain the diagnostic and retry only this initialization error.
        log.rename(log.with_suffix(".clock-error"))
    if result.returncode != 0 or not finished(job):
        raise RuntimeError(str(log) + "\n" + log.read_text()[-870:])
    if not (p / "summary.json").exists():
        return "rejected"
    s = read(p / "summary.json")
    return f'{s["stop_reason"]} gap={s["all_minimum_gap_mm"]:.1f}mm'


def batch(tags, suites, workers, where=None):
    if any(s in ("fresh","front") for s in suites):
        from validation import plan
        print("Validation plan SHA-256",plan(),flush=True)
    tasks = list(dict.fromkeys(job for tag in tags for suite in suites for job in jobs(tag, suite)
                               if not where or job[1] in where or job[4] in where or job[5] in where))
    if not tasks:
        raise ValueError("No matching trials")
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, job): job for job in tasks}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                state = f.result()
            except Exception:
                for old in futures:
                    old.cancel()
                raise
            print(f"{i}/{len(tasks)} {time.monotonic()-t:.1f}s", *futures[f], state, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", help="one or more comma-separated variants")
    parser.add_argument("suites", nargs="+")
    parser.add_argument("-j", type=int, default=4)
    parser.add_argument("--where", nargs="+")
    args = parser.parse_args()
    batch(args.tags.split(","), args.suites, args.j, args.where)
