"""Print or execute the five offline VD25 line1 training stages under a fresh prefix."""

from pathlib import Path
import argparse
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "outputs/vd25_split_20261222"


def schedule(prefix):
    assert prefix.isidentifier() and prefix.isascii()
    stage = lambda name: prefix + "_" + name
    yield "train.py", stage("es1"), "--generations 80 --threads 14"
    yield "train.py", stage("es2"), (
        f"--initial {stage('es1')} --mask 0 --precision --generations 90 --directions 14 --threads 13 "
        "--horizon 650 --valhorizon 800 --sigma 0.32 --lr 0.125 --seed 69511"
    )
    yield "train_speed.py", stage(
        "speed1"
    ), f"--parent {stage('es2')} --interp-source {stage('es1')} --generations 60"
    yield "train_speed.py", stage("speed2"), (
        f"--parent {stage('speed1')} --generations 90 --directions 12 --batch 9 --horizon 500 "
        "--valhorizon 650 --seed 529812 --interp 0 --legs 0.24 --arm 0.40 --sigma 0.26 --lr 0.135 "
        "--noise 0.7 --robust"
    )
    yield "train_line.py", stage("line1"), f"--parent {stage('speed2')}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    jobs = list(schedule(args.prefix))
    if args.run:
        for _, tag, _ in jobs:
            for path in (OUT / "training" / tag, OUT / "models" / tag):
                if path.exists():
                    raise FileExistsError(path)
        for path in [
            OUT / "training/camera.npy",
            OUT / "training/noise.npy",
            OUT / "training/snapshots/end.npz",
        ]:
            if not path.is_file():
                raise FileNotFoundError(path)
    for script, tag, opts in jobs:
        cmd = [sys.executable, "-u", str(HERE / script), tag] + shlex.split(opts)
        print(shlex.join(cmd), flush=True)
        if args.run:
            subprocess.run(cmd, cwd=HERE, check=True)
    if args.run:
        subprocess.run([sys.executable, str(HERE / "verify_line.py"), jobs[-1][1]], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
