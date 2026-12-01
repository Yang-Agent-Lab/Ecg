"""Verify exported coverage, recomputed AP and contrasts against formal fold files."""
import json

import numpy as np
from sklearn.metrics import average_precision_score

from evaluate import SUMMARY, TABLES
from inputs import HELD, OUT, SEEDS, TASKS, fold, identity, load_data
from model import ARMS, FM, GATE, SPEC


def main():
    summary = json.loads((OUT / SUMMARY).read_text())
    if summary["status"] != "complete" or not (OUT / TABLES).read_text().strip():
        raise RuntimeError("Formal summary or table incomplete")
    data = load_data()
    sites = data["site"]
    cohorts = {"pooled_3main": sites != "cpsc_supplemental",
               **{site: sites == site for site in np.unique(sites)}}
    scores = {a: np.full((len(SEEDS), len(sites), len(TASKS)), np.nan) for a in ARMS}
    for i, seed in enumerate(SEEDS):
        for held in HELD:
            _, val, target = fold(data, held)
            with np.load(OUT / f"formal_{seed}_{held}.npz", allow_pickle=False) as z:
                identity(z["val_rows"], data["rows"][val], "non-target validation row order")
                identity(z["target_rows"], data["rows"][target], "target validation row order")
                for a in ARMS:
                    scores[a][i, target] = z[f"{a}__1"]
            gate = summary["fold_parameters"][held]["seed_parameters"][str(seed)][GATE]
            spec = summary["fold_parameters"][held]["seed_parameters"][str(seed)][SPEC]
            identity(gate["weight_bigru_at_zero"], spec["weight_bigru"], "gate initialization")
    checks = 0
    for cname, subset in cohorts.items():
        selected = (data["role"] == "V") & subset
        labels = data["y4"][selected]
        c = summary["cohorts"][cname]
        identity(c["records"], selected.sum(), "cohort size")
        assert len(c["arms"]) == 10 and len(c["contrasts"]) == 45
        for a, cube in scores.items():
            out = c["arms"][a]
            assert len(out["by_seed"]) == 6
            p = cube[:, selected].mean(0)
            for j, disease in enumerate(TASKS):
                reported = out["metrics"][f"{disease}.AP"]
                if labels[:, j].sum():
                    np.testing.assert_allclose(reported, average_precision_score(labels[:, j], p[:, j]),
                                               rtol=0, atol=1e-15)
                else:
                    assert reported is None
                checks += 1
        for pair, stats in c["contrasts"].items():
            a, b = pair.split("_minus_")
            for metric, stat in stats.items():
                ma, mb = (c["arms"][arm]["metrics"][metric] for arm in (a, b))
                if ma is None or mb is None:
                    assert stat is None
                else:
                    assert ma - mb == stat["delta"]
                    assert stat["positive_seeds"] == sum(d is not None and d > 0 for d in stat["seed_deltas"])
                    assert 0 <= stat["valid_bootstrap_draws"] <= 10_000
                    if stat["ci95"] is not None:
                        lo, hi = stat["ci95"]
                        assert lo <= hi and 0 < stat["p_two_sided"] <= 1
    pooled = summary["cohorts"]["pooled_3main"]["arms"][FM]["metrics"]
    historical = summary["historical_audit"]["anchors"]
    for k, stat in (("macro_AP", "fm_macro"), ("PVC.AP", "fm_pvc")):
        np.testing.assert_allclose(pooled[k], historical[stat]["reference"], rtol=0, atol=1e-6)
    print(f"VERIFIED {checks} AP cells, 225 patient-paired comparisons, 180 predictions and scope")


if __name__ == "__main__":
    main()
