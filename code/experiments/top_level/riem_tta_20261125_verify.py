"""Verify aggregate consistency and complete arm/fold/seed coverage."""

import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
summary = json.loads((root / "summary_20261125_riem_tta_3axis_4disease_6seed.json").read_text())
assert summary["status"] == "ALL_DONE_EXIT_0"
assert summary["boundary"]["records"] == 7112
assert summary["boundary"]["validation_records"] == 1764
assert not summary["boundary"]["alignment_target_labels_accessed"]
assert not summary["boundary"]["locked_test_payload_accessed"]
assert summary["audit"]["stage2_determinism_max_error"] == 0
assert max(r["max_error"] for r in summary["audit"]["runs"]) < 1e-10
assert summary["axis_audit"]["frozen_axis_1_3_max_abs_error"] == 0
assert summary["stage2_device"]["kind"] == "cpu" or summary["stage2_device"]["physical_gpu"] in (1, 2, 3)
diseases = summary["diseases"]
seeds = set(map(str, summary["seeds"]))
for letter, conditions, n_arms, n_comparisons in (
    ("a", {"clean", "gain", "global_mix", "local_mix"}, 5, 3),
    ("b", {"clean", "global_mix"}, 4, 3),
):
    part = summary[f"part_{letter}"]
    assert set(part["tables"]) == conditions
    assert part["bootstrap_resamples"] == 10_000
    assert len(part["fold_selection"]) == n_arms
    for by_fold in part["fold_selection"].values():
        assert set(by_fold) == {"PTB-XL", "Chapman-Ningbo", "CPSC"}
        for by_disease in by_fold.values():
            assert set(by_disease) == set(diseases)
            for d in by_disease.values():
                assert set(d["runs"]) == (seeds if letter == "b" else {"0"})
                assert 0 <= d["ensemble_threshold"] <= 1
    for cond, table in part["tables"].items():
        assert len(table) == n_arms
        for arm, cohorts in table.items():
            assert cohorts["all_dev_v"]["records"] == 1764
            assert cohorts["pooled_3main"]["records"] + cohorts["cpsc_supplemental"]["records"] == 1764
            if letter == "b":
                assert set(cohorts["per_seed_pooled_3main"]) == seeds
            for name, value in cohorts.items():
                scored = value.values() if name == "per_seed_pooled_3main" else (value,)
                for stats in scored:
                    aps = [stats[d]["ap"] for d in diseases]
                    if None not in aps:
                        assert math.isclose(sum(aps) / len(aps), stats["macro_ap"], abs_tol=1e-14)
                    for d in diseases:
                        assert all(value is None or 0 <= value <= 1.00000000000001
                                   for value in stats[d].values())
        pairs = part["pairwise_pooled_3main"][cond]
        assert len(pairs) == n_comparisons
        for contrast, result in pairs.items():
            left, right = contrast.split(" vs ")
            a, b = table[left]["pooled_3main"], table[right]["pooled_3main"]
            for d in diseases:
                for metric, endpoint in result[d].items():
                    assert math.isclose(endpoint["delta"], a[d][metric] - b[d][metric], abs_tol=1e-14)
                    assert 0 < endpoint["p_two_sided"] <= 1
                    assert 0 < endpoint["bootstrap_valid"] <= 10_000
            assert math.isclose(result["macro_ap"]["delta"], a["macro_ap"] - b["macro_ap"], abs_tol=1e-14)
            if letter == "b":
                rs = result["macro_ap"]
                assert rs["positive_seeds"] == sum(v > 0 for v in rs["per_seed_delta"].values())
print("SUMMARY_VERIFIED")
