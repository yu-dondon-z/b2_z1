"""Small paired check of two encoder extrapolations. No change to the candidate."""
from statistics import median
from study import OUT, TRIALS, jobs, save, table, read
from evaluate import score, summary


def analyse():
    rows = []
    groups = []
    reference = {}
    for lag_ms in (0, 18):
        for advance_ms, tag in ((0, "bend3"), (6, "bendp6"), (10, "bendp10")):
            group = f"reserved_lag{lag_ms:02d}_{tag}"
            block = [score(j) for j in jobs(tag, "legdelay") if j[4] == group]
            assert len(block) == 10
            for r in block:
                assert r["leg_ms"] == lag_ms
                r["advance_ms"] = advance_ms
                r["short_returns"] = read(TRIALS/r["file"]/"summary.json")["short_returns"]
                same = tuple(r[k] for k in ("road_key","mass","yaw_deg","offset_m","arm_ms","actor_hash"))
                assert reference.setdefault(r["seed"],same) == same
            rows.extend(block)
            metric = summary(block)
            metric.update(advance_ms=advance_ms, leg_ms=lag_ms,
                          peak_median=median(r["request_peak"] for r in block),
                          peak_max=max(r["request_peak"] for r in block),
                          returns=sum(r["short_returns"] for r in block),
                          chains=sum(r["rapid_count"] >= 2 for r in block),
                          failed=[r["seed"] for r in block if not r["done"]])
            groups.append(metric)
            print(lag_ms,advance_ms,metric["done"],metric["pass80"],
                  round(metric["peak_median"],4),round(metric["peak_max"],4),
                  metric["returns"],metric["slip_mm_per_m"],metric["brake_pitch_pp"])
    assert len(reference) == 10
    save(OUT/"results/projection.json",groups)
    table(OUT/"results/projection.csv",rows)


if __name__ == "__main__":
    analyse()
