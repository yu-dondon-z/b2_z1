"""Re-check all frozen sensor stress tests with the final diameter veto."""

import torch, cv2
from paths import OUT, read, table, save
from scale_guard import Checked, Guarded
from sensor_check import run


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    sensor = Checked()
    result = []
    for old in read(OUT / "passive_challenges.json"):
        r, _ = run(old["name"], old["mode"], sensor, Guarded)
        r.update(prior_peak=old["peak"], prior_active=old["active"])
        if r["name"] in ("longer", "shorter") or r["mode"] in (
            "near",
            "far",
            "holes",
            "shift",
            "stale",
            "old_encoder",
            "missing",
            "top_cut",
            "cut_edge",
        ):
            assert r["peak"] == 0.0, r
        result.append(r)
    save(OUT / "final_challenges.json", result)
    table(OUT / "final_challenges.csv", result)
    print("sequences", len(result), "frames reused", sum(d["total"] for d in result))


if __name__ == "__main__":
    main()
