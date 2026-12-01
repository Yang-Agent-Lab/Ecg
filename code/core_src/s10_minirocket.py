"""BSPC 补充实验 2：MiniRocket 基线（Dempster et al., KDD 2021），同一 LOSO 划分、标签掩码与种子。

流程（每个 测试源 × 种子）：
  1. 在训练集随机 10,000 条上拟合多变量 MiniRocket（约 1 万个卷积核特征，random_state = 种子）
  2. 变换训练/验证/测试集；按训练集统计量标准化
  3. 每类一个岭回归分类器（只用标签掩码为 1 的样本）；正则系数在验证集上按 AUROC 选取；
     对所有类共享一次特征分解，代价与类别数无关
  4. 在 noise.py 定义的同一测试子集、同一噪声样本上评测抗噪性

输出：results/minirocket_per_class.csv、results/minirocket_summary.csv、results/noise_curves_minirocket.csv
需要 aeon（推荐）或 sktime。用法：python s10_minirocket.py --n_jobs 20
"""
import argparse
import inspect
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

import config as C
from noise import add_noise, conditions, test_subset
from pipeline import drop_degenerate, evaluate, make_split

ALPHAS = np.logspace(-1, 6, 15)


# ---------------------------------------------------------------- MiniRocket 加载（兼容不同库版本）
def make_minirocket(seed, n_jobs, n_kernels=10000):
    try:
        from aeon.transformations.collection.convolution_based import MiniRocket as MR
        lib = "aeon"
    except ImportError:
        try:
            from aeon.transformations.collection.convolution_based import MiniRocketMultivariate as MR
            lib = "aeon"
        except ImportError:
            from sktime.transformations.panel.rocket import MiniRocketMultivariate as MR
            lib = "sktime"
    params = inspect.signature(MR.__init__).parameters
    kw = {"random_state": seed}
    kw["n_kernels" if "n_kernels" in params else "num_kernels"] = n_kernels
    if "n_jobs" in params:
        kw["n_jobs"] = n_jobs
    return MR(**kw), lib


def transform(mr, X, batch=5000):
    out = []
    for a in range(0, len(X), batch):
        Z = mr.transform(np.asarray(X[a:a + batch], dtype=np.float64))
        out.append(np.asarray(Z, dtype=np.float32))
    return np.concatenate(out)


class FakeRocket:
    """仅供无 aeon 环境下测试流程：随机投影 + 非线性。"""

    def __init__(self, seed, n_kernels=500):
        self.rng, self.k = np.random.default_rng(seed), n_kernels

    def fit(self, X):
        self.W = self.rng.normal(size=(X.shape[1] * 20, self.k)).astype(np.float32)
        return self

    def transform(self, X):
        Xs = np.asarray(X, dtype=np.float32)[:, :, ::50].reshape(len(X), -1)
        return np.tanh(Xs @ self.W)


# ---------------------------------------------------------------- 多标签岭回归（共享特征分解）
class RidgeEig:
    def __init__(self, Z):
        Z = np.ascontiguousarray(Z, dtype=np.float32)
        G = (Z.T @ Z).astype(np.float64)          # float32 矩阵乘更快、省内存；特征分解用 float64
        self.lam, self.V = np.linalg.eigh(G)
        self.lam = np.maximum(self.lam, 0)

    def path(self, Z, y):
        """返回 {alpha: w}；y 已中心化。"""
        c = self.V.T @ (Z.T @ y.astype(np.float32)).astype(np.float64)
        return {a: self.V @ (c / (self.lam + a)) for a in ALPHAS}


class MultiLabelRidge:
    def fit(self, Ztr, Ytr, Mtr, Zva, Yva, Mva):
        self.mu, self.sd = Ztr.mean(0), Ztr.std(0) + 1e-6
        Ztr = (Ztr - self.mu) / self.sd
        Zva = (Zva - self.mu) / self.sd
        self.w = np.full((C.N_CLASSES, Ztr.shape[1]), np.nan)
        self.b = np.zeros(C.N_CLASSES)
        self.th = np.zeros(C.N_CLASSES)
        eig_cache = {}
        for c in range(C.N_CLASSES):
            mt, mv = Mtr[:, c] == 1, Mva[:, c] == 1
            yt = Ytr[mt, c].astype(np.float64)
            if mt.sum() == 0 or len(np.unique(yt)) < 2:
                continue
            key = mt.tobytes() if not mt.all() else "all"
            if key not in eig_cache:
                eig_cache[key] = RidgeEig(Ztr if key == "all" else Ztr[mt])
            Zc = Ztr if key == "all" else Ztr[mt]
            ym = yt.mean()
            path = eig_cache[key].path(Zc, yt - ym)
            yv = Yva[mv, c]
            best = (-1, ALPHAS[-1])
            if mv.sum() and len(np.unique(yv)) == 2:
                for a, w in path.items():
                    s = roc_auc_score(yv, Zva[mv] @ w)
                    if s > best[0]:
                        best = (s, a)
            self.w[c], self.b[c] = path[best[1]], ym
            if mv.sum() and len(np.unique(yv)) == 2:
                sv = Zva[mv] @ self.w[c] + ym
                grid = np.quantile(sv, np.linspace(0.05, 0.95, 19))
                self.th[c] = grid[int(np.argmax([f1_score(yv, sv >= t, zero_division=0) for t in grid]))]
        return self

    def scores(self, Z):
        Z = (Z - self.mu) / self.sd
        S = np.full((len(Z), C.N_CLASSES), np.nan)
        ok = np.isfinite(self.w).all(axis=1)
        S[:, ok] = Z @ self.w[ok].T + self.b[ok]
        return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--sources", nargs="+", default=C.SOURCE_NAMES)
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--n_fit", type=int, default=10000)
    ap.add_argument("--n_sub", type=int, default=1000)
    ap.add_argument("--fake", action="store_true", help="测试流程用：不依赖 aeon 的伪变换")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(f"{args.proc}/meta.csv")
    meta = drop_degenerate(meta, np.load(f"{args.proc}/covs.npy"))
    X = np.load(f"{args.proc}/X.npy", mmap_mode="r")
    Y, M = np.load(f"{args.proc}/Y.npy"), np.load(f"{args.proc}/M.npy")
    valid = meta.valid_len.values

    per_class, summ, noise_rows = [], [], []
    t0 = time.time()
    for ts in args.sources:
        if (meta.source == ts).sum() == 0:
            continue
        for seed in args.seeds:
            t1 = time.time()
            tr, va, te = make_split(meta, ts, seed)
            rng = np.random.default_rng(seed)
            fit_idx = np.sort(rng.choice(tr, min(args.n_fit, len(tr)), replace=False))
            if args.fake:
                mr, lib = FakeRocket(seed), "fake"
            else:
                mr, lib = make_minirocket(seed, args.n_jobs)
            mr.fit(np.asarray(X[fit_idx], dtype=np.float64))
            Ztr, Zva, Zte = (transform(mr, X[i]) for i in (tr, va, te))
            t_feat = time.time() - t1
            clf = MultiLabelRidge().fit(Ztr, Y[tr], M[tr], Zva, Y[va], M[va])
            rows = evaluate(clf.scores(Zte), Y[te], M[te], clf.th)
            for r in rows:
                per_class.append(dict(model="minirocket", test_source=ts, seed=seed, **r))
            mac = float(np.mean([r["auroc"] for r in rows]))
            summ.append(dict(model="minirocket", test_source=ts, seed=seed, macro_auroc=mac,
                             macro_f1=float(np.mean([r["f1"] for r in rows])), n_features=Ztr.shape[1],
                             feature_s=round(t_feat, 1), total_s=round(time.time() - t1, 1), lib=lib))

            # 抗噪性（与 s09 相同的子集与噪声样本）
            sub = test_subset(te, seed, args.n_sub)
            Xc = np.asarray(X[sub], dtype=np.float32)
            cache = {}
            for kind, lv in conditions():
                key = ("clean", 0.0) if lv == 0 else (kind, lv)
                if key not in cache:
                    Zn = transform(mr, add_noise(Xc, valid[sub], kind, lv, seed))
                    r = evaluate(clf.scores(Zn), Y[sub], M[sub], np.zeros(C.N_CLASSES))
                    cache[key] = (float(np.mean([x["auroc"] for x in r])), len(r))
                noise_rows.append(dict(model="minirocket", test_source=ts, seed=seed, kind=kind, level=lv,
                                       macro_auroc=cache[key][0], n_classes=cache[key][1], n_records=len(sub)))

            pd.DataFrame(per_class).to_csv(out / "minirocket_per_class.csv", index=False)
            pd.DataFrame(summ).to_csv(out / "minirocket_summary.csv", index=False)
            pd.DataFrame(noise_rows).to_csv(out / "noise_curves_minirocket.csv", index=False)
            print(f"[{ts:<15s} seed {seed}] macro-AUROC {mac:.4f}  特征 {Ztr.shape[1]} 维，"
                  f"用时 {(time.time() - t1) / 60:.1f} 分钟（累计 {(time.time() - t0) / 60:.1f}）", flush=True)

    s = pd.DataFrame(summ)
    print("\n" + s.groupby("test_source").macro_auroc.agg(["mean", "std"]).round(4).to_string())
    print("四源平均：", s.groupby("seed").macro_auroc.mean().agg(["mean", "std"]).round(4).to_dict())


if __name__ == "__main__":
    main()
