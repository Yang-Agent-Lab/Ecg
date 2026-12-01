"""Load frozen development rows and verify the historical prediction anchors."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

import multitask_confounder_highpass_stage1_6seed_20261124 as mt4
import riem_tta_3axis_4disease_6seed_20261125 as axis

OUT = Path(__file__).resolve().parent
ROOT = Path(".scratch")
FM = ROOT / "20261125-fm-riem-cal-6seed"
GRU = ROOT / "20261124-multitask-confounder-highpass-stage1-6seed" / "frozen_bigru"
S2 = ROOT / "20261124-mt4-stage2-riemann-concat-and-mlp-6seed"
AXIS = ROOT / "20261125-riem-tta-3axis-4disease-6seed"
SEEDS = tuple(range(101, 107))
TASKS = ("PVC", "PAC", "AF", "RBBB")
HELD = mt4.HELD_SOURCES
V2_SHA = "f099cbfb7de22b2a8520fae78d07bd8e4879bc1d4b59aa31fe34f3452e9ba45e"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def identity(observed, expected, name):
    if not np.array_equal(observed, expected):
        raise ValueError(f"Frozen row or value mismatch: {name}")


def finite(value, shape, name):
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}: {value.shape}, expected finite {shape}")
    return value


def fold(data, held):
    return tuple(np.flatnonzero(mask) for mask in (
        (data["source"] != held) & (data["role"] == "T"),
        (data["source"] != held) & (data["role"] == "V"),
        (data["source"] == held) & (data["role"] == "V"),
    ))


def cache_paths(seed, held):
    filename = f"{held}__fm_ft_mt4.npz"
    return {"fm_logits": FM / "stage1" / f"seed{seed}" / filename,
            "fm_prob": FM / "predictions" / f"seed{seed}" / filename,
            "bigru": GRU / f"hp_aug_mt4_s1__seed{seed}__{held}.npz",
            **{geo: S2 / "bigru" / f"seed{seed}" / f"{held}__mt4_concat_{geo}.npz"
               for geo in ("riem40_s20", "euc40_s20")}}


def read_fold(data, seed, held, load_embedding=False):
    _, val, target = fold(data, held)
    rows, y = data["rows"], data["y4"]
    paths = cache_paths(seed, held)
    with np.load(paths["fm_logits"], allow_pickle=False) as z:
        identity(z["rows"], rows, paths["fm_logits"])
        fm_z = finite(z["z_all"].astype(np.float64), (7112, 4), paths["fm_logits"])
    with np.load(paths["fm_prob"], allow_pickle=False) as z:
        t = finite(z["temperature"], (4,), "FM temperature")
        fm_v, fm_t = [], []
        for ix, key, container in ((val, "val", fm_v), (target, "target", fm_t)):
            identity(z[f"{key}_rows"], rows[ix], paths["fm_prob"])
            p = finite(z[f"{key}_prob"], (len(ix), 4), "FM probability")
            identity(expit(fm_z[ix] / t), p, "FM stored calibration")
            container.append(p)
    with np.load(paths["bigru"], allow_pickle=False) as z:
        identity(z["val_idx"], val, paths["bigru"])
        identity(z["tgt_idx"], target, paths["bigru"])
        base = finite(z["z_all"], (7112, 4), paths["bigru"])
        h = finite(z["h_all"], (7112, 256), "BiGRU embedding") if load_embedding else None
    temperature = np.array([axis.temperature(base[val, j].astype(float), y[val, j]) for j in range(4)])
    result = {"fm": (fm_v[0], fm_t[0]), "fm_temperature": t, "bigru_z": base, "bigru_h": h,
              "bigru_temperature": temperature, "bigru": (expit(base[val] / temperature),
                                                           expit(base[target] / temperature))}
    for geo in ("riem40_s20", "euc40_s20"):
        with np.load(paths[geo], allow_pickle=False) as z:
            identity(z["val_idx"], val, paths[geo])
            identity(z["tgt_idx"], target, paths[geo])
            pair = (finite(z["val_probs_cal"], (len(val),), paths[geo]),
                    finite(z["tgt_probs_cal"], (len(target),), paths[geo]))
            if any(np.any((p < 0) | (p > 1)) for p in pair):
                raise ValueError(f"Invalid probability: {geo}")
            result[geo] = pair
    return result


def load_data():
    data = axis.frozen_inputs()
    data.pop("wave", None)
    data.pop("valid_mask", None)
    return data


def historical_audit(data):
    identity(digest(OUT / "frozen_preregistration.md"), V2_SHA, "preregistration SHA-256")
    summary_paths = {folder.name: folder / "summary.json" for folder in (FM, S2, AXIS)}
    values = {k: json.loads(path.read_text()) for k, path in summary_paths.items()}
    fm = values[FM.name]["cohorts"]["pooled_3main"]["arms"]["fm_ft_mt4"]
    raw_base = values[AXIS.name]["part_b"]["tables"]["clean"]["bigru_mt4_s1"]["pooled_3main"]
    s2 = values[S2.name]["architectures"]["bigru"]["pooled_3main"]["arms"]
    expected = {"fm_macro": fm["macro_AP_four_diseases"], "fm_pvc": fm["AP"],
                "bigru_macro": raw_base["macro_ap"], "bigru_pvc": raw_base["PVC"]["ap"],
                "riem40_pvc": s2["mt4_concat_riem40_s20"]["ens_ap"],
                "euc40_pvc": s2["mt4_concat_euc40_s20"]["ens_ap"]}
    ix = np.flatnonzero((data["role"] == "V") & (data["site"] != "cpsc_supplemental"))
    groups = np.char.add(np.char.add(data["source"][ix], "::"), data["groups"][ix])
    identity((len(ix), len(np.unique(groups))), (1556, 1484), "primary cohort size")
    cube = {name: np.full((6, 7112, 4 if name in ("fm", "bigru") else 1), np.nan)
            for name in ("fm", "bigru", "riem40_s20", "euc40_s20")}
    files = {str(p): digest(p) for p in summary_paths.values()}
    for name in ("axis1_3_cache.npz", "axis2_mats_cache.npz"):
        path = AXIS / name
        files[str(path)] = digest(path)
        with np.load(path, allow_pickle=False) as z:
            identity(z["rows"], data["rows"], name)
            if "stress_rows" in z:
                identity(z["stress_rows"], data["rows"][data["role"] == "V"], "saved V rows")
    for i, seed in enumerate(SEEDS):
        for held in HELD:
            _, _, target = fold(data, held)
            values = read_fold(data, seed, held, load_embedding=True)
            for name, out in cube.items():
                out[i, target] = values[name][1].reshape(len(target), -1)
            files.update({str(p): digest(p) for p in cache_paths(seed, held).values()})
    ap = {}
    for name, out in cube.items():
        p = out[:, ix].mean(0)
        finite(p, (len(ix), out.shape[-1]), name)
        ap[name] = [float(average_precision_score(data["y4"][ix, j], p[:, j]))
                    for j in range(p.shape[1])]
    actual = {"fm_macro": float(np.mean(ap["fm"])), "fm_pvc": ap["fm"][0],
              "bigru_macro": float(np.mean(ap["bigru"])), "bigru_pvc": ap["bigru"][0],
              "riem40_pvc": ap["riem40_s20"][0], "euc40_pvc": ap["euc40_s20"][0]}
    anchors = {k: {"reference": expected[k], "recomputed": actual[k],
                   "abs_error": abs(expected[k] - actual[k])} for k in expected}
    passed = all(a["abs_error"] < 1e-6 for a in anchors.values())
    report = {"passed": passed, "threshold": 1e-6, "prereg_sha256": V2_SHA,
              "T_V_records": 7112, "V_records": 1764, "pooled_records": 1556,
              "pooled_groups": 1484, "anchors": anchors, "files_sha256": files,
              "index_checks": "all stored rows and fold indices agree",
              "scope": "clean frozen development T/V; no locked payload accessed"}
    write_json(OUT / "historical_audit.json", report)
    print(f"HISTORICAL_AUDIT passed={passed} max_error={max(a['abs_error'] for a in anchors.values()):.9e}",
          flush=True)
    if not passed:
        raise RuntimeError("Preregistered historical anchors failed")
    return report


if __name__ == "__main__":
    historical_audit(load_data())
