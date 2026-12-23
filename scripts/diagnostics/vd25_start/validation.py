"""Paired routes defined after freezing bend3. No access from perception or control."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from study import HERE, OUT, EXPECTED, read, save, digest

NAMES = ("low_left", "low_right", "med_left", "med_right", "tight_left", "tight_right")
NOISE = ("blank", "near_blank", "adjacent", "branch", "brief")


def fresh(label, i):
    index = NAMES.index(label)
    difficulty, right = divmod(index, 2)
    assert 0 <= i < 10
    seed = 96310 + 10*index + i
    rng = np.random.default_rng(seed)
    def draw(a, b, n=4):
        return round(float(rng.uniform(a, b)), n)
    k0 = (.21, .36, .46)[difficulty]
    offsets = (.04, .07, .10)[difficulty]
    angles = (3., 4., 5.)[difficulty]
    tip = (0.777, 0.025, -0.269)
    spec = dict(
        seed=seed, delay_ms=int(rng.integers(0, 10))*2, lag_ms=(80,120,160)[(10*index+i)%3],
        road=("right" if right else "left"),
        offset=draw(-offsets, offsets), yaw=draw(-angles, angles, 3),
        curve_start=draw(-.61, -.30), curvature=draw(k0, k0+(.15,.10,.04)[difficulty]),
        model=label, down=24.67+draw(-.65,.65), side=1.16+draw(-.55,.55),
        tip=[round(x+draw(-.006,.006),4) for x in tip],
        mass=draw(.8,1.2), camera_shift=draw(.025,.035))
    assert .0 <= spec["curvature"] <= .50
    return spec


def extra_jobs(tag, suite):
    if suite == "fresh":
        for label in NAMES:
            for i in range(10):
                yield tag, label, i, 0, "reserved_fresh_"+tag, "normal", 0
    elif suite == "front":
        for signal in NOISE:
            for i in range(2):
                yield tag,"recent",i,0,"attack_"+signal+"_"+tag,"normal",2
    else:
        raise ValueError(suite)


def plan():
    data = dict(actors={"trim2":EXPECTED,"bend3":EXPECTED},
                revision=2, supersedes="2ba8724e79d6cf74bc6041ddbc3e67e7bc1df14ff45ef4b1cf85b831b9a6a6f4",
                change="Upper bound 0.55 exceeded simulator support. Use 0.46 to 0.50 for both tight curves. Repeat all trials.",
                code={f:digest(HERE/f) for f in ("entry.py","arc.py","corridor.py","validation.py")},
                tests=[fresh(label,i) for label in NAMES for i in range(10)],
                front=list(extra_jobs("bend3","front")))
    p = OUT/"validation_plan.json"
    if p.is_file():
        assert read(p) == read_data(data)
    else:
        save(p,data)
    return digest(p)


def read_data(value):
    import json
    return json.loads(json.dumps(value))


def attack(bgr, name, index, seq):
    """Corrupt the simulated *current image*, before the neural segmenter.

    Both controls see the same schedule. The sign only mirrors the injected
    distractor on the two routes. No changed metadata or modified masks.
    """
    if not 48 <= seq < (49 if name=="brief" else 74):
        return bgr
    shot = bgr.copy()
    if name in ("brief","blank"):
        shot.fill(142)
    elif name=="near_blank":
        shot[325:] = 150
    elif name in ("adjacent","branch"):
        shift = (52 if index==0 else -52)
        gray = bgr[:,:,1]
        y,x = np.where(gray<65)
        if name=="branch":
            d = np.rint(np.clip((331-y)*.96,0,abs(shift))).astype(int) * np.sign(shift)
        else:
            d = shift
        col = x+d
        s = (y>=215)&(col>=0)&(col<640)
        shot[y[s],col[s]]=bgr[y[s],x[s]]
    else:
        raise ValueError(name)
    return shot


@contextmanager
def disturbance(job, path):
    import front_geometry
    _, _, index, _, group, _, _ = job
    name = group[7:-(len(job[0])+1)]
    assert name in NOISE
    cls = front_geometry.BoardRearPerception
    original = cls.process_paired_front
    rows = []

    def observe(self, fm, bgr, rm, rear):
        seq = fm["sequence"]
        observed = attack(bgr,name,index,seq)
        answer = original(self,fm,observed,rm,rear)
        rows.append(dict(seq=seq,changed=int(np.count_nonzero(np.any(observed!=bgr,axis=2))),
                         valid=bool(answer.get("valid")),reason=answer.get("reason"),
                         added=(answer.get("front_filter") or {}).get("extra_current_pixels",0),
                         uv=answer.get("waypoints_uv",[])))
        return answer

    with patch.object(cls,"process_paired_front",observe):
        yield
    save(path/"disturbance.json",rows)


if __name__=="__main__":
    print(plan())
