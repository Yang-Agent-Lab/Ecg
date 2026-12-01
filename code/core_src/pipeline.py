"""LOSO 划分、黎曼对齐、切空间特征、多标签分类器与评估指标。"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import config as C
import riemann as R
from features import BAND_KEYS

warnings.filterwarnings("ignore", category=ConvergenceWarning)

FEATSET_BANDS = {
    "whole": ["whole"],
    "bands": ["P", "QRS", "STT"],
    "whole+bands": ["whole", "P", "QRS", "STT"],
}


# ================================================================ 数据质量
def drop_degenerate(meta, covs, verbose=True):
    """把协方差不是有效 SPD 的记录（如全零/平线信号）标记为 ok=0，下游一律排除。

    返回更新后的 meta 副本。
    """
    meta = meta.copy()
    c = np.nan_to_num(covs, nan=0.0, posinf=0.0, neginf=0.0)
    fin = np.isfinite(covs).all(axis=(1, 2, 3))
    min_eig = np.linalg.eigvalsh(c).min(axis=(1, 2))
    tr = np.trace(c, axis1=2, axis2=3).min(axis=1)
    bad = (~fin) | (min_eig <= 1e-10) | (tr <= 1e-8)
    newly = bad & (meta.ok.values == 1)
    if verbose and newly.any():
        recs = meta.loc[newly, ["source", "record"]].astype(str).agg("/".join, axis=1).tolist()
        print(f"[数据质量] 剔除 {int(newly.sum())} 条协方差退化的记录（全零或平线信号）：{', '.join(recs[:10])}"
              + (" …" if len(recs) > 10 else ""))
    meta.loc[bad, "ok"] = 0
    return meta


# ================================================================ 划分
def make_split(meta, test_source, seed, val_frac=C.VAL_FRAC):
    """留一源：test_source 全部作测试；其余源按患者 85:15 分训练/验证（按源分层）。"""
    ok = meta.ok.values == 1
    test_idx = np.where(ok & (meta.source.values == test_source))[0]
    tr, va = [], []
    for s in C.SOURCE_NAMES:
        if s == test_source:
            continue
        idx = np.where(ok & (meta.source.values == s))[0]
        if len(idx) == 0:
            continue
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        a, b = next(gss.split(idx, groups=meta.patient.values[idx]))
        tr.append(idx[a])
        va.append(idx[b])
    return np.concatenate(tr), np.concatenate(va), test_idx


# ================================================================ 对齐
class Aligner:
    """黎曼对齐。covs 形状 (N, B, 8, 8)，B 对应 BAND_KEYS。

    variant:
      none            不对齐；切空间参考点 = 训练集合并黎曼均值
      train_rc        训练各源分别重中心化到 I；测试源用训练集合并均值白化（严格域泛化，不看测试统计量）
      test_rc         训练同上；测试源用其自身无标签均值重中心化（无监督测试时适配）
      test_rc_stretch test_rc + 各源离散度拉伸到训练合并离散度
    """

    def __init__(self, variant, max_n=C.MEAN_SUBSAMPLE, seed=0):
        assert variant in C.ALIGN_VARIANTS
        self.variant, self.max_n = variant, max_n
        self.rng = np.random.default_rng(seed)

    def _mean(self, Cs):
        return R.mean_riemann(Cs, max_n=self.max_n, rng=self.rng)

    def fit(self, covs, src):
        B = covs.shape[1]
        self.sources = np.unique(src)
        self.pool_mean = [self._mean(covs[:, b]) for b in range(B)]
        self.src_mean = {s: [self._mean(covs[src == s, b]) for b in range(B)] for s in self.sources}
        if self.variant == "test_rc_stretch":
            rc = self.transform_train(covs, src, apply_stretch=False)
            self.target_disp = [R.dispersion_identity(rc[:, b]) for b in range(B)]
            self.src_factor = {
                s: [np.sqrt(self.target_disp[b] / max(R.dispersion_identity(rc[src == s, b]), 1e-12))
                    for b in range(B)] for s in self.sources}
        return self

    def transform_train(self, covs, src, apply_stretch=True):
        if self.variant == "none":
            return covs
        out = np.empty_like(covs)
        for s in np.unique(src):
            m = src == s
            for b in range(covs.shape[1]):
                out[m, b] = R.recenter(covs[m, b], self.src_mean[s][b])
                if apply_stretch and self.variant == "test_rc_stretch":
                    out[m, b] = R.stretch(out[m, b], self.src_factor[s][b])
        return out

    def transform_test(self, covs):
        out = np.empty_like(covs)
        for b in range(covs.shape[1]):
            if self.variant == "none":
                out[:, b] = covs[:, b]
            elif self.variant == "train_rc":
                out[:, b] = R.recenter(covs[:, b], self.pool_mean[b])
            else:  # test_rc / test_rc_stretch：用测试源自身无标签均值
                out[:, b] = R.recenter(covs[:, b], self._mean(covs[:, b]))
                if self.variant == "test_rc_stretch":
                    d = max(R.dispersion_identity(out[:, b]), 1e-12)
                    out[:, b] = R.stretch(out[:, b], np.sqrt(self.target_disp[b] / d))
        return out

    def refs(self, n):
        """各波段切空间参考点。"""
        if self.variant == "none":
            return self.pool_mean
        return [np.eye(n)] * len(self.pool_mean)


def tangent_features(covs_aligned, refs, featset):
    keys = FEATSET_BANDS[featset]
    feats = [R.tangent_space(covs_aligned[:, BAND_KEYS.index(k)], refs[BAND_KEYS.index(k)])
             for k in keys]
    return np.concatenate(feats, axis=1)


# ================================================================ 分类器
class MultiLabelLR:
    """每类一个逻辑回归；只用标签掩码=1 的样本训练；C 与 F1 阈值在验证集上选。"""

    def __init__(self, C_grid=(0.1, 1.0)):
        self.C_grid = C_grid
        self.models = [None] * C.N_CLASSES
        self.thresholds = np.full(C.N_CLASSES, 0.5)

    def fit(self, Ftr, Ytr, Mtr, Fva, Yva, Mva):
        self.scaler = StandardScaler().fit(Ftr)
        Ztr, Zva = self.scaler.transform(Ftr), self.scaler.transform(Fva)
        for c in range(C.N_CLASSES):
            mt, mv = Mtr[:, c] == 1, Mva[:, c] == 1
            yt, yv = Ytr[mt, c], Yva[mv, c]
            if mt.sum() == 0 or len(np.unique(yt)) < 2:
                continue
            best = (-1, None)
            for Cval in self.C_grid:
                clf = LogisticRegression(C=Cval, max_iter=2000).fit(Ztr[mt], yt)
                if mv.sum() > 0 and len(np.unique(yv)) == 2:
                    score = roc_auc_score(yv, clf.decision_function(Zva[mv]))
                else:
                    score = 0.0
                if score > best[0]:
                    best = (score, clf)
            self.models[c] = best[1]
            # F1 最优阈值（验证集）
            if mv.sum() > 0 and len(np.unique(yv)) == 2:
                p = best[1].predict_proba(Zva[mv])[:, 1]
                grid = np.linspace(0.05, 0.95, 19)
                f1s = [f1_score(yv, p >= t, zero_division=0) for t in grid]
                self.thresholds[c] = grid[int(np.argmax(f1s))]
        return self

    def predict_proba(self, F):
        Z = self.scaler.transform(F)
        P = np.full((len(F), C.N_CLASSES), np.nan)
        for c, m in enumerate(self.models):
            if m is not None:
                P[:, c] = m.predict_proba(Z)[:, 1]
        return P

    def coefs(self):
        """标准化特征上的系数 (N_CLASSES, D)，未训练的类为 NaN。"""
        D = self.scaler.n_features_in_
        W = np.full((C.N_CLASSES, D), np.nan)
        for c, m in enumerate(self.models):
            if m is not None:
                W[c] = m.coef_[0]
        return W


# ================================================================ 指标
def evaluate(P, Y, M, thresholds):
    """逐类指标（只在掩码=1 且正负样本都存在的类上计算）+ 宏平均。"""
    rows = []
    for c, name in enumerate(C.CLASSES):
        m = (M[:, c] == 1) & np.isfinite(P[:, c])
        y = Y[m, c]
        if m.sum() == 0 or len(np.unique(y)) < 2:
            continue
        p = P[m, c]
        yhat = p >= thresholds[c]
        rows.append(dict(cls=name, n=int(m.sum()), n_pos=int(y.sum()),
                         auroc=roc_auc_score(y, p),
                         f1=f1_score(y, yhat, zero_division=0),
                         precision=precision_score(y, yhat, zero_division=0),
                         recall=recall_score(y, yhat, zero_division=0)))
    return rows


def run_fold(covs, Y, M, meta, test_source, seed, variant, featsets, C_grid=(0.1, 1.0)):
    """一个 (测试源, 种子, 对齐方案)：对齐只做一次，各特征集分别训练。

    返回 (rows, extras)；extras 里有每个特征集的分类器和对齐器，供后续分析复用。
    """
    tr, va, te = make_split(meta, test_source, seed)
    src = meta.source.values
    al = Aligner(variant, seed=seed).fit(covs[tr], src[tr])
    Atr = al.transform_train(covs[tr], src[tr])
    Ava = al.transform_train(covs[va], src[va])
    Ate = al.transform_test(covs[te])
    refs = al.refs(covs.shape[-1])

    rows, extras = [], {"aligner": al, "refs": refs, "split": (tr, va, te), "models": {}}
    for fs in featsets:
        Ftr, Fva, Fte = (tangent_features(A, refs, fs) for A in (Atr, Ava, Ate))
        clf = MultiLabelLR(C_grid).fit(Ftr, Y[tr], M[tr], Fva, Y[va], M[va])
        P = clf.predict_proba(Fte)
        for r in evaluate(P, Y[te], M[te], clf.thresholds):
            rows.append(dict(test_source=test_source, seed=seed, variant=variant, featset=fs, **r))
        extras["models"][fs] = clf
    return rows, extras
