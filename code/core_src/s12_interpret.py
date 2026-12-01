"""第一轮修订 · 可解释性：把主方法的决策归因回原始导联空间，并验证其忠实性与稳定性。

背景：主方法在取矩阵对数前先用训练集合并黎曼均值 P 白化（X = P^{-1/2} Σ P^{-1/2}）。白化会混合导联，
因此切空间系数的坐标不能直接解释为原始导联。本脚本改为对原始协方差 Σ 做积分梯度（Integrated Gradients）：

  路径 Σ(t) = P + t(Σ − P)，基线为训练集合并均值 P（“平均记录”）；
  白化后 X(t) = I + t(X − I)，与 X 共享特征向量 U，矩阵对数的 Fréchet 导数在 U 基下是 Loewner 矩阵，
  对 t 积分后得到闭式解（双对数函数 Li₂）：
      A = (Σ − P) ∘ P^{-1/2} U (L̄ ∘ UᵀGU) Uᵀ P^{-1/2}
  其中 G 是该类分类器在该波段切空间上的系数矩阵。A 是原始导联空间中的 8×8 归因矩阵，
  满足完备性：ΣᵢⱼAᵢⱼ = z(Σ) − z(P)（脚本会检查）。

输出（results/interpret/）：
  attr_<测试源>_s<种子>.npz      每类在测试阳性样本上的平均归因（导联对矩阵、导联、波段）
  roar_<测试源>_s<种子>.csv      ROAR 忠实性检验：按重要性删去导联后重训，测试 AUROC 的下降
  summary_*.csv                  汇总表：原始空间导联/导联对排名、跨折稳定性、与旧（切空间系数）解释的一致性、ROAR
  figures_journal/fig4_raw_leadpair.*、fig5_raw_band.*、figR_roar.*

用法：python s12_interpret.py --workers 8              # 4 源 × 3 种子
      python s12_interpret.py --stage summary           # 只重新汇总与作图
"""
import argparse
import itertools
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import config as C
import riemann as R
from features import BAND_KEYS
from pipeline import Aligner, drop_degenerate, run_fold, tangent_features

FEATSET = "whole+bands"
BANDS = ["whole", "P", "QRS", "STT"]
NL = len(C.INDEP_IDX)
MAX_POS = 2000                                      # 每类最多用多少个阳性样本求平均归因
KS = (1, 2, 3)                                      # ROAR 删除的导联数
N_RANDOM = 5                                        # 每个 k 的随机删除次数


# ================================================================ 积分梯度（解析）
def class_G(clf, c):
    """第 c 类分类器在各波段切空间上的系数矩阵 G_b（对称，<G_b, S_b>_F 即该波段对得分的贡献）。"""
    m = clf.models[c]
    a = m.coef_[0] / clf.scaler.scale_                     # 对未标准化特征的系数
    iu, wt = R.triu_weights(NL)
    d = len(iu[0])
    Gs = []
    for b in range(len(BANDS)):
        ab = a[b * d:(b + 1) * d] * wt
        G = np.zeros((NL, NL))
        G[iu] = ab
        G = 0.5 * (G + G.T)                                # 对角 = a_ii；非对角 = a_ij·√2 / 2
        Gs.append(G)
    return Gs


def loewner_bar(lam):
    """∫₀¹ L(t) dt 的闭式解，L(t) 为 log 在特征值 μ(t)=1+t(λ−1) 处的 Loewner 矩阵。lam: (N, n)。

    对角：∫ 1/μᵢ dt = log λᵢ/(λᵢ−1)；非对角：[Li₂(1−λⱼ) − Li₂(1−λᵢ)]/(λᵢ−λⱼ)，用 scipy.special.spence 计算。
    （早期版本用 32 点 Gauss–Legendre 求积，在白化后出现极小特征值时误差可达 30%，已弃用。）
    """
    from scipy.special import spence

    def dlog(x):
        near = np.abs(x - 1) < 1e-8
        return np.where(near, 1.0 - 0.5 * (x - 1), np.log(x) / np.where(near, 1.0, x - 1))

    a, b = lam[..., :, None], lam[..., None, :]
    den = a - b
    close = np.abs(den) < 1e-7 * np.maximum(np.abs(a), 1e-300)
    off = (spence(b) - spence(a)) / np.where(close, 1.0, den)
    return np.where(close, dlog(0.5 * (a + b)), off)


def ig_attr(Sig, P, G):
    """Sig: (N, n, n) 原始协方差；P: 基线（训练合并均值）；G: 系数矩阵。返回 A: (N, n, n)。"""
    Pi = R.invsqrtm(P)
    X = Pi @ Sig @ Pi
    lam, U = np.linalg.eigh(0.5 * (X + np.swapaxes(X, -1, -2)))
    Lb = loewner_bar(lam)
    Gu = np.swapaxes(U, -1, -2) @ G @ U
    H = Pi @ (U @ (Lb * Gu) @ np.swapaxes(U, -1, -2)) @ Pi
    return (Sig - P) * H


def record_attr(covs_sub, al, clf, c):
    """一组记录对第 c 类的归因：返回 (N, 4, n, n)，以及完备性残差。"""
    Gs = class_G(clf, c)
    A = np.stack([ig_attr(covs_sub[:, b], al.pool_mean[b], Gs[b]) for b in range(len(BANDS))], axis=1)
    # 完备性检查：Σ A = z(Σ) − z(P)
    F = tangent_features(al.transform_test(covs_sub), al.refs(NL), FEATSET)
    base = np.stack([np.stack(al.pool_mean)] * 1)
    F0 = tangent_features(al.transform_test(base), al.refs(NL), FEATSET)
    m = clf.models[c]
    z = m.decision_function(clf.scaler.transform(F))
    z0 = m.decision_function(clf.scaler.transform(F0))[0]
    resid = np.abs(A.sum(axis=(1, 2, 3)) - (z - z0)).max() / max(np.abs(z - z0).max(), 1e-9)
    return A, resid


def lead_scores(A):
    """(N, 4, n, n) → 每条记录每个导联的归因 (N, n)：导联对归因平分给两个导联（行和）。"""
    return A.sum(axis=1).sum(axis=-1)


# ================================================================ ROAR：删导联后重训
def fit_one_class(Ftr, ytr, Fva, yva, Fte, yte):
    sc = StandardScaler().fit(Ftr)
    Ztr, Zva, Zte = sc.transform(Ftr), sc.transform(Fva), sc.transform(Fte)
    best = (-1, None)
    for Cv in (0.1, 1.0):
        m = LogisticRegression(C=Cv, max_iter=2000).fit(Ztr, ytr)
        s = roc_auc_score(yva, m.decision_function(Zva)) if len(np.unique(yva)) == 2 else 0
        if s > best[0]:
            best = (s, m)
    return roc_auc_score(yte, best[1].decision_function(Zte))


# ================================================================ 每个 (测试源, 种子)
def fold_job(args):
    proc, out, ts, seed = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    meta = pd.read_csv(f"{proc}/meta.csv")
    covs = np.load(f"{proc}/covs.npy")
    meta = drop_degenerate(meta, covs, verbose=False)
    Y, M = np.load(f"{proc}/Y.npy"), np.load(f"{proc}/M.npy")
    src = meta.source.values
    _, ex = run_fold(covs, Y, M, meta, ts, seed, "train_rc", [FEATSET])
    tr, va, te = ex["split"]
    al, clf = ex["aligner"], ex["models"][FEATSET]
    rng = np.random.default_rng(seed)

    pair = np.full((C.N_CLASSES, NL, NL), np.nan)        # 阳性样本平均（有符号）导联对归因（四个波段合计）
    pair_abs = np.full((C.N_CLASSES, NL, NL), np.nan)
    lead = np.full((C.N_CLASSES, NL), np.nan)            # 阳性样本平均 |导联归因|
    band = np.full((C.N_CLASSES, len(BANDS)), np.nan)    # 阳性样本平均 |波段归因|（波段内元素绝对值之和）
    lead_val = np.full((C.N_CLASSES, NL), np.nan)        # 验证集上的导联重要性（用于 ROAR 排序，避免看测试集）
    resid_max = 0.0
    for c in range(C.N_CLASSES):
        if clf.models[c] is None:
            continue
        for split, store in ((te, "test"), (va, "val")):
            pos = split[(M[split, c] == 1) & (Y[split, c] == 1)]
            if len(pos) < 5:
                continue
            if len(pos) > MAX_POS:
                pos = np.sort(rng.choice(pos, MAX_POS, replace=False))
            A, res = record_attr(covs[pos], al, clf, c)
            resid_max = max(resid_max, res)
            if store == "test":
                As = A.sum(axis=1)
                pair[c] = As.mean(0)
                pair_abs[c] = np.abs(As).mean(0)
                lead[c] = np.abs(lead_scores(A)).mean(0)
                band[c] = np.abs(A).sum(axis=(2, 3)).mean(0)
            else:
                lead_val[c] = np.abs(lead_scores(A)).mean(0)
    np.savez_compressed(Path(out) / f"attr_{ts}_s{seed}.npz", pair=pair, pair_abs=pair_abs, lead=lead,
                        band=band, lead_val=lead_val, coef=clf.coefs(), resid=resid_max)

    # ---------------- ROAR
    full_auc = [c for c in range(C.N_CLASSES)
                if clf.models[c] is not None and len(np.unique(Y[te][M[te, c] == 1, c])) == 2]
    rand_sets = {k: [tuple(sorted(rng.choice(NL, k, replace=False))) for _ in range(N_RANDOM)] for k in KS}
    cache = {}

    def feats_without(removed):
        if removed not in cache:
            keep = [i for i in range(NL) if i not in removed]
            sub = covs[:, :, keep][:, :, :, keep]
            a2 = Aligner("train_rc", seed=seed).fit(sub[tr], src[tr])
            refs = a2.refs(len(keep))
            cache[removed] = tuple(tangent_features(A, refs, FEATSET) for A in (
                a2.transform_train(sub[tr], src[tr]), a2.transform_train(sub[va], src[va]), a2.transform_test(sub[te])))
        return cache[removed]

    rows = []
    for c in full_auc:
        if not np.isfinite(lead_val[c]).all():
            continue
        order = np.argsort(-lead_val[c])
        mt, mv, me = M[tr, c] == 1, M[va, c] == 1, M[te, c] == 1
        if len(np.unique(Y[va][mv, c])) < 2:
            continue
        # 基准：不删导联、用同一单类拟合流程重训（保证与删导联后的比较口径一致）
        Ftr, Fva, Fte = feats_without(())
        base_auc = fit_one_class(Ftr[mt], Y[tr][mt, c], Fva[mv], Y[va][mv, c], Fte[me], Y[te][me, c])
        for k in KS:
            plans = [("top", tuple(sorted(order[:k]))), ("bottom", tuple(sorted(order[-k:])))]
            plans += [("random", s) for s in rand_sets[k]]
            for kind, removed in plans:
                Ftr, Fva, Fte = feats_without(removed)
                auc = fit_one_class(Ftr[mt], Y[tr][mt, c], Fva[mv], Y[va][mv, c], Fte[me], Y[te][me, c])
                rows.append(dict(test_source=ts, seed=seed, cls=C.CLASSES[c], k=k, kind=kind,
                                 removed="+".join(C.INDEP_LEADS[i] for i in removed),
                                 auroc=auc, auroc_full=base_auc, drop=base_auc - auc))
    pd.DataFrame(rows).to_csv(Path(out) / f"roar_{ts}_s{seed}.csv", index=False)
    return ts, seed, resid_max, (time.time() - t0) / 60


# ================================================================ 汇总与作图
def pair_label(i, j):
    a, b = C.INDEP_LEADS[i], C.INDEP_LEADS[j]
    return a if i == j else f"{a}–{b}"


def summary(out, fig_dir):
    out, fig_dir = Path(out), Path(fig_dir)
    files = sorted(out.glob("attr_*.npz"))
    if not files:
        raise SystemExit("没有找到 attr_*.npz，请先运行计算阶段")
    D = [dict(np.load(f)) for f in files]
    tags = [f.stem[5:] for f in files]
    print(f"读取 {len(D)} 个折；完备性最大相对残差 {max(float(d['resid']) for d in D):.2e}")
    iu = np.triu_indices(NL)

    # 1) 原始空间导联对重要性（四个波段合计、阳性样本平均、跨折平均），对称矩阵：导联对 = A_ij + A_ji
    pair = np.nanmean(np.stack([d["pair"] for d in D]), axis=0)
    pair_sym = pair + pair.transpose(0, 2, 1) - pair * np.eye(NL)[None]
    np.save(out / "raw_leadpair.npy", pair_sym)
    rows, stab = [], []
    old = np.nanmean(np.stack([R.vec_to_sym(np.nan_to_num(d["coef"][:, :36]), NL) for d in D]), axis=0)
    for c, name in enumerate(C.CLASSES):
        if not np.isfinite(pair_sym[c]).all():
            continue
        v = pair_sym[c][iu]
        for r, j in enumerate(np.argsort(-np.abs(v))[:5], 1):
            rows.append(dict(cls=name, rank=r, pair=pair_label(iu[0][j], iu[1][j]), attribution=round(float(v[j]), 4)))
        # 2) 跨折稳定性：12 个折之间导联对向量的两两 Spearman 相关
        vecs = [(d["pair"][c] + d["pair"][c].T - d["pair"][c] * np.eye(NL))[iu] for d in D
                if np.isfinite(d["pair"][c]).all()]
        rho = [spearmanr(a, b)[0] for a, b in itertools.combinations(vecs, 2)]
        lead_rank = [np.argsort(-d["lead"][c]) for d in D if np.isfinite(d["lead"][c]).all()]
        top1 = pd.Series([C.INDEP_LEADS[r[0]] for r in lead_rank]).value_counts()
        # 3) 与旧解释（整段特征切空间系数）的一致性
        ov = old[c][iu]
        stab.append(dict(cls=name, n_folds=len(vecs), stability_spearman_mean=np.mean(rho),
                         stability_spearman_min=np.min(rho), top_lead_mode=top1.index[0],
                         top_lead_freq=f"{top1.iloc[0]}/{len(lead_rank)}",
                         agree_with_tangent_coef_spearman=spearmanr(v, ov)[0],
                         old_top_pair=pair_label(iu[0][np.argmax(np.abs(ov))], iu[1][np.argmax(np.abs(ov))]),
                         new_top_pair=pair_label(iu[0][np.argmax(np.abs(v))], iu[1][np.argmax(np.abs(v))])))
    pd.DataFrame(rows).to_csv(out / "summary_raw_top_pairs.csv", index=False, encoding="utf-8-sig")
    st = pd.DataFrame(stab)
    st.to_csv(out / "summary_stability.csv", index=False, encoding="utf-8-sig")
    print("\n跨折稳定性与新旧解释一致性：\n" + st.round(3).to_string(index=False))

    # 4) 导联重要性（|归因|）与波段占比（原始空间）
    lead = np.nanmean(np.stack([d["lead"] for d in D]), axis=0)
    lead_df = pd.DataFrame(lead / np.nansum(lead, axis=1, keepdims=True), index=C.CLASSES, columns=C.INDEP_LEADS)
    lead_df.round(4).to_csv(out / "summary_raw_lead_share.csv", encoding="utf-8-sig")
    band = np.nanmean(np.stack([d["band"] for d in D]), axis=0)
    band_df = pd.DataFrame(band[:, 1:] / np.nansum(band[:, 1:], axis=1, keepdims=True), index=C.CLASSES,
                           columns=["P", "QRS", "STT"])
    band_df.round(4).to_csv(out / "summary_raw_band_share.csv", encoding="utf-8-sig")
    print("\n原始空间导联重要性占比：\n" + lead_df.round(3).to_string())
    print("\n原始空间波段占比（不含整段）：\n" + band_df.round(3).to_string())

    # 5) ROAR
    roar = pd.concat([pd.read_csv(f) for f in sorted(out.glob("roar_*.csv"))])
    roar.to_csv(out / "summary_roar_all.csv", index=False)
    per = (roar.groupby(["test_source", "seed", "cls", "k", "kind"]).drop.mean().reset_index())
    tab = per.groupby(["k", "kind"]).drop.agg(["mean", "std", "count"]).unstack("kind")
    # 配对比较：top vs random、top vs bottom（同一 测试源 × 种子 × 类别 × k）
    wide = per.pivot_table(index=["test_source", "seed", "cls", "k"], columns="kind", values="drop").dropna()
    from scipy.stats import wilcoxon
    tests = []
    for k in KS:
        w = wide.xs(k, level="k")
        for other in ("random", "bottom"):
            d = w["top"] - w[other]
            tests.append(dict(k=k, comparison=f"top − {other}", mean_diff=d.mean(), frac_positive=(d > 0).mean(),
                              n=len(d), wilcoxon_p=wilcoxon(d).pvalue if len(d) > 5 else np.nan))
    tests = pd.DataFrame(tests)
    tab.round(4).to_csv(out / "summary_roar_table.csv", encoding="utf-8-sig")
    tests.round(4).to_csv(out / "summary_roar_tests.csv", index=False, encoding="utf-8-sig")
    print("\nROAR：删去 k 个导联后重训，测试 AUROC 的平均下降：\n" + tab.round(4).to_string())
    print("\n配对检验：\n" + tests.round(4).to_string(index=False))
    figures(pair_sym, band_df, per, fig_dir)


def figures(pair_sym, band_df, per, fig_dir):
    import journal_figs as J
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    J.setup()
    # 图 4（新）：原始导联空间的导联对归因
    vmax = np.nanmax(np.abs(pair_sym))
    fig, axes = plt.subplots(3, 4, figsize=(190 * J.MM, 148 * J.MM), constrained_layout=True)
    axes = axes.ravel()
    mask = np.triu(np.ones((NL, NL), dtype=bool), k=1)
    for c, ax in enumerate(axes[:11]):
        m = np.ma.masked_where(mask, pair_sym[c])
        im = ax.imshow(m, cmap=J.DIVERGING, vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(NL), C.INDEP_LEADS)
        ax.set_yticks(range(NL), C.INDEP_LEADS)
        ax.tick_params(length=0, labelsize=6)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(C.CLASSES[c], pad=2, fontweight="bold")
        if np.isfinite(pair_sym[c]).all():
            low = np.where(mask, 0, np.abs(pair_sym[c]))
            i, j = np.unravel_index(np.argmax(low), low.shape)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=J.INK, lw=0.9))
    ax = axes[11]
    ax.axis("off")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.5, aspect=12, location="bottom", shrink=0.9)
    cb.set_label("Integrated-gradients attribution\n(raw lead space, mean over positive test records)", fontsize=6.5)
    cb.outline.set_linewidth(0.5)
    ax.text(0.5, 0.78, "Diagonal: lead variance\nOff-diagonal: lead-pair covariance\nBox: largest |attribution|",
            transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color=J.INK2, linespacing=1.5)
    J.save(fig, fig_dir, "fig4_raw_leadpair")

    # 图 5（新）：原始空间波段占比
    sh = band_df.copy()
    sh.columns = ["P wave", "QRS", "ST-T"]
    sh = sh.dropna()
    dom = sh.values.argmax(axis=1)
    order = sorted(range(len(sh)), key=lambda i: (dom[i], -sh.values[i, dom[i]]))
    sh = sh.iloc[order]
    fig, ax = plt.subplots(figsize=(90 * J.MM, 88 * J.MM), constrained_layout=True)
    im = ax.imshow(sh.values, cmap=J.SEQ, vmin=0, vmax=max(0.6, sh.values.max()), aspect="auto")
    ax.set_xticks(range(3), sh.columns)
    ax.set_yticks(range(len(sh)), sh.index)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(sh.shape[0]):
        for j in range(3):
            v = sh.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color=J.text_color(im.cmap(im.norm(v))), fontweight="bold" if j == sh.values[i].argmax() else None)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, len(sh)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_label("Share of |attribution| (raw lead space)")
    cb.outline.set_linewidth(0.5)
    J.save(fig, fig_dir, "fig5_raw_band")

    # ROAR 图：每类 + 全部类平均
    styles = {"top": ("Most important first", "#D55E00", "-", "o"),
              "random": ("Random", J.GRAY, "--", "s"),
              "bottom": ("Least important first", "#0072B2", ":", "^")}
    fig, ax = plt.subplots(figsize=(90 * J.MM, 62 * J.MM), constrained_layout=True)
    g = per.groupby(["test_source", "seed", "k", "kind"]).drop.mean().groupby(["k", "kind"]).agg(["mean", "std"])
    for kind, (lab, col, ls, mk) in styles.items():
        s = g.xs(kind, level="kind")
        ax.errorbar([0] + list(s.index), [0] + list(s["mean"]), yerr=[0] + list(s["std"]), color=col, ls=ls,
                    marker=mk, ms=3.2, capsize=1.5, elinewidth=0.6, label=lab)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Number of leads removed and model retrained (ROAR)")
    ax.set_ylabel("Drop in per-class AUROC")
    J.ygrid(ax)
    ax.legend(loc="upper left")
    J.save(fig, fig_dir, "figR_roar")
    print(f"图已保存到 {fig_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR / "interpret_v2"))
    ap.add_argument("--fig", default=str(C.FIG_DIR / "journal"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--sources", nargs="+", default=C.SOURCE_NAMES)
    ap.add_argument("--stage", choices=["all", "summary"], default="all")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        meta = pd.read_csv(f"{args.proc}/meta.csv")
        jobs = [(args.proc, args.out, ts, s) for ts in args.sources for s in args.seeds
                if (meta.source == ts).any() and not (Path(args.out) / f"roar_{ts}_s{s}.csv").exists()]
        print(f"待计算 {len(jobs)} 个折（已完成的会跳过），{args.workers} 个工作进程", flush=True)
        t0 = time.time()
        with Pool(min(args.workers, max(1, len(jobs)))) as pool:
            for ts, s, res, mins in pool.imap_unordered(fold_job, jobs):
                print(f"  完成 {ts} seed {s}：用时 {mins:.1f} 分钟，完备性相对残差 {res:.1e}"
                      f"（累计 {(time.time() - t0) / 60:.1f} 分钟）", flush=True)
    summary(args.out, args.fig)


if __name__ == "__main__":
    main()
