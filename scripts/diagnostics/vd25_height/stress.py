"""Recheck the signed schedule on archival RGB-D and frozen synthetic camera strips.

This deliberately uses the more permissive assumption that every track
frame is delivered on time. It cannot certify control behavior on hardware.
"""

from unittest.mock import patch
import torch
import cv2
from paths import OUT, read, save, table
from stabilized import Settled
from outline import Extended
from sensor_check import run
import archives


class CheckSchedule(Settled):
    def __init__(self, early=True):
        super().__init__(early)
        self.history = []

    def sample(self, row):
        super().sample(row)
        self.history.append(dict(seq=row["seq"], trim=self.want, proposal=self.target))


def schedule():
    camera = Extended()
    result = []
    for r in read(OUT / "final_challenges.json"):
        schedule = CheckSchedule()
        a, samples = run(r["name"], r["mode"], camera, lambda _: schedule)
        h = schedule.history
        assert len(samples) == len(h)
        a.update(
            minimum_request=min(k["trim"] for k in h),
            maximum_request=max(k["trim"] for k in h),
            up=sum(k["trim"] < 0 for k in h),
            down=sum(k["trim"] > 0 for k in h),
        )
        if r["mode"] in (
            "near",
            "far",
            "missing",
            "stale",
            "shift",
            "holes",
            "old_encoder",
            "top_cut",
            "cut_edge",
        ):
            assert a["up"] == a["down"] == a["active"] == 0, a
        if r["name"] in ("longer", "shorter"):
            assert a["active"] == a["down"] == 0, a
        result.append(a)
    table(OUT / "trim_challenges.csv", result)
    save(OUT / "trim_challenges.json", result)
    return result


def archive():
    controllers = []

    def new(early):
        gate = CheckSchedule(early)
        controllers.append(gate)
        return gate

    with patch.object(archives, "Checked", Extended), patch.object(archives, "Guarded", new):
        frames = list(archives.field_data())
    nominal = read(OUT / "observation.json")["frames"]
    assert len(frames) == len(nominal)
    assert len(controllers) == len({r["run"] for r in nominal})
    for r, t in zip(frames, nominal):
        assert (r["run"], r["seq"], r["phase"]) == (t["run"], t["seq"], t["phase"])
        if t["phase"] == "other":
            continue
        assert not r["eligible"] and not r["target"]
        assert r["new_reject"] == t["new_reject"]
    for gate in controllers:
        assert not any(v["proposal"] != 0 or v["trim"] != 0 for v in gate.history)
    table(OUT / "field_trim2.csv", frames)
    d = dict(
        n=len(frames),
        runs=len(controllers),
        tracking=sum(r["phase"] == "tracking" for r in frames),
        considered=sum(len(g.history) for g in controllers),
        qualified=sum(bool(r.get("eligible")) for r in frames),
        ready=sum(r["phase"] == "ready" for r in frames),
    )
    save(OUT / "field_trim2.json", d)
    print(d)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    archive()
    data = schedule()
    print("frozen replays", len(data), sum(r["total"] for r in data))
    print("signed down", [(x["name"], x["mode"], x["down"]) for x in data if x["down"]])
    print("signed up", [(x["name"], x["mode"], x["up"]) for x in data if x["up"]])
