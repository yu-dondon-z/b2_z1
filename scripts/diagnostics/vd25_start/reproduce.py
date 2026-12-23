"""Recreate five offline movies, or seven with --extras, in a fresh VD25 checkout.

Use one process per run. No live transport is opened. Keep existing campaign
directories intact. A new VD25_TRIALS location is required for any new capture.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
import subprocess
import sys

from study import HERE, TRIALS, OUT, digest, read, folder, save
from sweep import run
from record import selection, recorded

TAKES = [("bend4","long"),("bend4","left"),("bend3","rear"),("bend4","rear"),("bend4","high"),("bend4","bend"),("trim2","bend")]


def verify_captures():
    # Use control, pose and camera files for exact reproducibility. Final spectator
    # images can vary with the GPU's antialiasing and video encoder.
    hashes={}
    for tag,name in TAKES:
        p=recorded(name,tag)
        assert read(p/"match.json")["identical"]
        for path in sorted(p.iterdir()):
            if path.suffix in (".npz",".npy",".json",".png"):
                hashes[str(path.relative_to(TRIALS/"recordings"))]=digest(path)
    assert len(hashes)==148
    expected=OUT/"results/capture_hashes.json"
    if expected.exists():
        for name,h in read(expected).items():
            assert hashes[name]==h, name
        assert read(expected)==hashes
    else:
        save(expected,hashes)
    print(f"Verified {len(hashes)} captured simulation files.",flush=True)


def child(args):
    subprocess.run([sys.executable,"-u",*args],cwd=HERE,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j",type=int,default=2,choices=(1,2,3,4))
    parser.add_argument("--resume",action="store_true",help="Reuse successful captures after checking metadata")
    parser.add_argument("--check-only",action="store_true",help="Read existing simulation files without rendering")
    parser.add_argument("--extras",action="store_true",help="Also render R5R and full rear degradation")
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    if a.check_only:
        return verify_captures()
    assert TRIALS != OUT
    (OUT/"media").mkdir(exist_ok=True,parents=True)
    tasks = []
    for tag,name in TAKES:
        p = recorded(name,tag)
        if p.exists():
            if not a.resume:
                raise FileExistsError(f"Inspect previous recording {p} or use a new VD25_TRIALS")
            match = read(p/"match.json")
            ref = folder(selection(name,tag))
            assert match["identical"] and match["profile"] == name and match["tag"] == tag
            assert (p/"cameras.npz").is_file() and (p/"preparation.npz").is_file()
            assert digest(p/"summary.json") == digest(ref/"summary.json")
        else:
            tasks.append(["record.py",tag,name])
    with ThreadPoolExecutor(max_workers=a.j) as pool:
        jobs = [selection(name,tag) for tag,name in TAKES]
        for j,result in zip(jobs,pool.map(run,jobs)):
            print(*j,result,flush=True)
        list(pool.map(child,tasks))
        verify_captures()
        list(pool.map(child,[["cinema.py","long"],["cinema.py","rear"],
                             ["cinema.py","full"],["cinema.py","comparison"],["nozzle.py"]]))
    kinds=["full","comparison","nozzle","long","rear"]
    if a.extras:
        child(["legacy.py","--only-video"])
        child(["legacy_movie.py"])
        if not (TRIALS/"sensor_capture").exists() or not a.resume:
            child(["sensor_capture.py","--example"])
        child(["sensor_movie.py"])
        kinds+=["legacy","optics"]
    for kind in kinds:
        movie = OUT/"media"/("vd25_"+kind+".mp4")
        meta = read(movie.with_suffix(".json"))
        assert meta["sha256"] == digest(movie) and all(r.get("identical",r.get("same_initial",False)) for r in meta["trials"])
        print(movie.name,meta["frames"],meta["sha256"],flush=True)


if __name__ == "__main__":
    main()
