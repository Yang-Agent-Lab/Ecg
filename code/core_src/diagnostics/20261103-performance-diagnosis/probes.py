"""Small deterministic in-memory probes; prints JSON, writes no artifacts."""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
import pandas
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as C
from features import lw_cov, sample_cov, band_samples
from pipeline import Aligner, MultiLabelLR, evaluate
from s03_run_loso import summarize, to_markdown

cs = np.array([[[[1., 0.], [0., 1.]]], [[[9., 0.], [0., 9.]]]])
src = np.array(['a', 'b'])
x = np.array([[[[4., 0.], [0., 4.]]]])
al = Aligner('train_rc').fit(cs, src)
train = al.transform_train(x, np.array(['a']))
test = al.transform_test(x)
none = Aligner('none').fit(cs, src)
z = np.array([[1., 4., 2., 6., 0.], [2., -1., 3., 5., 1.]])
perm = [3, 0, 4, 2, 1]
offset = np.array([[12.], [-8.]])
windows, count = band_samples(np.arange(20.).reshape(2, 10), np.array([3, 7]), 10, (-1, 2))
n = C.N_CLASSES
f = np.array([[0.], [1.], [2.], [3.]])
ytr = np.zeros((4, n), dtype=int)
ytr[:, 0] = [0, 1, 0, 1]
mask = np.zeros_like(ytr)
mask[:, :2] = 1
clf = MultiLabelLR(C_grid=(1.,)).fit(f, ytr, mask, f, ytr, mask)
yt = np.zeros_like(ytr)
yt[:, 0] = [0, 1, 0, 1]
yt[:, 1] = [0, 1, 0, 1]
plr = clf.predict_proba(f)
pd = np.full((4, n), .5)
pd[:, 0] = [.1, .9, .2, .8]
pd[:, 1] = [.9, .1, .8, .2]
lr = evaluate(plr, yt, mask, clf.thresholds)
deep = evaluate(pd, yt, mask, np.full(n, .5))
one = pandas.DataFrame([dict(test_source='Georgia', seed=42, variant='none', featset='whole', cls='one', auroc=.8, f1=.7, precision=.6, recall=.5)])
summary = summarize(one)
result = {
 'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pandas.__version__, 'sklearn': sklearn.__version__},
 'align': {'pool_mean': al.pool_mean[0].tolist(), 'same_input_source_a_train': train[0, 0].tolist(), 'same_input_test': test[0, 0].tolist(), 'none_train_equals_input': bool(np.allclose(none.transform_train(x, np.array(['a'])), x)), 'none_test_equals_input': bool(np.allclose(none.transform_test(x), x)), 'none_ref_equals_pool': bool(np.allclose(none.refs(2)[0], none.pool_mean[0]))},
 'covariance': {'sample_permutation_max_diff': float(np.max(np.abs(sample_cov(z) - sample_cov(z[:, perm])))), 'lw_permutation_max_diff': float(np.max(np.abs(lw_cov(z) - lw_cov(z[:, perm])))), 'lw_shift_max_diff': float(np.max(np.abs(lw_cov(z) - lw_cov(z + offset)))), 'window_count': count, 'window_selected_samples': windows.tolist()},
 'evaluation': {'lr_nan_class_1': bool(np.isnan(plr[:, 1]).all()), 'lr_classes': [r['cls'] for r in lr], 'deep_classes': [r['cls'] for r in deep], 'lr_macro_auc': float(np.mean([r['auroc'] for r in lr])), 'deep_macro_auc': float(np.mean([r['auroc'] for r in deep])), 'deep_shared_class_auc': deep[0]['auroc']},
 'summary': {'input_sources': 1, 'input_seeds': 1, 'output_sources': summary.test_source.tolist(), 'std_is_nan': bool(summary.auroc_std.isna().all()), 'markdown': to_markdown(summary)},
}
print(json.dumps(result, indent=2, ensure_ascii=False))
