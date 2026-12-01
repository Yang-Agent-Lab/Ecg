"""Reproduce and validate the recovered three-lead posture cell."""
import json
import numpy as np
from run import DIR, INCART, LEADS, SECOND, STOP, characterize, posture, sha, wfdb

first_attempt = DIR / "replay_attempt_1"
resume_manifest = json.loads((first_attempt / "record_hashes.json").read_text())
for name, digest in resume_manifest.items():
    assert sha(DIR / "records" / name) == digest
with np.load(DIR / "smoke_final/one_record.npz") as before, np.load(DIR / "smoke_recovery/one_record.npz") as after:
    for field in ("scores", "drop", "y", "patient", "fold"):
        np.testing.assert_array_equal(before[field], after[field])
print("All old artifact hashes and the full two-lead-configuration smoke output match.", flush=True)

record = wfdb.rdrecord(str(INCART / "raw/I02"))
leads = LEADS[0]
signal = np.ascontiguousarray(record.p_signal[:, [record.sig_name.index(x) for x in leads]])
target = posture(signal, 2)
scores, rejected, first, detections, cpu = characterize(
    target, np.empty(0, dtype=np.int64), leads, STOP, SECOND
)
assert scores.shape == (1800, 8) and np.isfinite(scores).all()
print({"recovered_prior_failing_case": "I02 3 leads posture_mix", "one_second_scores": len(scores),
       "quality_gate_rejections": int(rejected)}, flush=True)
