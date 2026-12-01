"""统一噪声评测：在完全相同的测试子集和噪声样本上比较各模型（见 noise.py）。

模型：
  riemann_w     黎曼主方法（train_rc），整段特征
  riemann_wb    黎曼主方法（train_rc），整段 + 分波段特征
  cnn / cnn_aug / coral / fuse   深度模型，读取 s05 保存的 results/deep/<tag>.pt（需要 PyTorch）

输出：results/noise_curves.csv（每行一个 模型 × 测试源 × 种子 × 噪声类型 × 强度 的宏 AUROC）

用法：python s09_noise_eval.py --workers 20
      python s09_noise_eval.py --models riemann_w riemann_wb      # 只评测黎曼（不需要 GPU）
"""
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from features import BAND_KEYS, record_covs
from noise import add_noise, conditions, test_subset
from pipeline import Aligner, drop_degenerate, evaluate, make_split, run_fold, tangent_features

DEEP = ["cnn", "cnn_aug", "coral", "fuse"]


def _covs_chunk(args):
    Xc, vc = args
    out = np.zeros((len(Xc), len(BAND_KEYS), len(C.INDEP_IDX), len(C.INDEP_IDX)))
    for k in range(len(Xc)):
        r = record_covs(Xc[k], int(vc[k]))
        out[k] = np.stack([r[b] for b in BAND_KEYS])
    return out


def covs_parallel(pool, Xs, valid, chunk=50):
    jobs = [(Xs[a:a + chunk], valid[a:a + chunk]) for a in range(0, len(Xs), chunk)]
    return np.concatenate(pool.map(_covs_chunk, jobs))


def macro(P, Y, M):
    r = evaluate(P, Y, M, np.full(C.N_CLASSES, 0.5))
    return (float(np.mean([x["auroc"] for x in r])) if r else np.nan), len(r)


def deep_tag(model, ts, seed):
    return (f"fuse_train_rc_whole+bands_{ts}_s{seed}" if model == "fuse" else f"{model}_na_na_{ts}_s{seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR))
    ap.add_argument("--models", nargs="+", default=["riemann_w", "riemann_wb"] + DEEP)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--sources", nargs="+", default=C.SOURCE_NAMES)
    ap.add_argument("--n_sub", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_csv = Path(args.out) / "noise_curves.csv"
    meta = pd.read_csv(f"{args.proc}/meta.csv")
    covs = np.load(f"{args.proc}/covs.npy")
    meta = drop_degenerate(meta, covs)
    X = np.load(f"{args.proc}/X.npy", mmap_mode="r")
    Y, M = np.load(f"{args.proc}/Y.npy"), np.load(f"{args.proc}/M.npy")
    valid_all = meta.valid_len.values
    src = meta.source.values

    deep_models = [m for m in args.models if m in DEEP]
    if deep_models:
        import torch
        from s05_deep_baseline import ResNet1d, predict
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"深度模型评测设备：{dev}")

    conds = conditions()
    rows = []
    pool = Pool(args.workers)
    t0 = time.time()
    for ts in args.sources:
        if (meta.source == ts).sum() == 0:
            continue
        for seed in args.seeds:
            tr, va, te = make_split(meta, ts, seed)
            sub = test_subset(te, seed, args.n_sub)
            Xclean = np.asarray(X[sub], dtype=np.float32)
            vsub = valid_all[sub]
            Ysub, Msub = Y[sub], M[sub]

            # 含噪信号与对应协方差（强度为 0 的条件只算一次）
            noisy, ncovs = {}, {}
            for kind, lv in conds:
                key = ("clean", 0.0) if lv == 0 else (kind, lv)
                if key not in noisy:
                    noisy[key] = add_noise(Xclean, vsub, kind, lv, seed)
                    ncovs[key] = covs_parallel(pool, noisy[key], vsub)
            ckey = lambda kind, lv: ("clean", 0.0) if lv == 0 else (kind, lv)

            def record(model, kind, lv, P):
                auc, nc = macro(P, Ysub, Msub)
                rows.append(dict(model=model, test_source=ts, seed=seed, kind=kind, level=lv,
                                 macro_auroc=auc, n_classes=nc, n_records=len(sub)))

            # 黎曼方法：重新拟合（与 s03 完全相同的流程）
            rm = [m for m in args.models if m.startswith("riemann")]
            if rm:
                fss = {"riemann_w": "whole", "riemann_wb": "whole+bands"}
                _, ex = run_fold(covs, Y, M, meta, ts, seed, "train_rc", [fss[m] for m in rm])
                for m in rm:
                    clf = ex["models"][fss[m]]
                    for kind, lv in conds:
                        A = ex["aligner"].transform_test(ncovs[ckey(kind, lv)])
                        record(m, kind, lv, clf.predict_proba(tangent_features(A, ex["refs"], fss[m])))

            # 深度模型：读取训练好的权重
            for m in deep_models:
                ckpt = Path(args.out) / "deep" / f"{deep_tag(m, ts, seed)}.pt"
                if not ckpt.exists():
                    print(f"[跳过] 找不到 {ckpt.name}")
                    continue
                samp = np.asarray(X[np.sort(np.random.default_rng(0).choice(tr, min(len(tr), 5000), replace=False))])
                mu = torch.from_numpy(samp.mean(axis=(0, 2), keepdims=True)[0].astype(np.float32)).to(dev)
                sd = torch.from_numpy((samp.std(axis=(0, 2), keepdims=True)[0] + 1e-6).astype(np.float32)).to(dev)
                n_extra, al = 0, None
                if m == "fuse":
                    al = Aligner("train_rc", seed=seed).fit(covs[tr], src[tr])
                    refs = al.refs(covs.shape[-1])
                    Ftr = tangent_features(al.transform_train(covs[tr], src[tr]), refs, "whole+bands")
                    fm, fsd = Ftr.mean(0), Ftr.std(0) + 1e-6
                    n_extra = Ftr.shape[1]
                model = ResNet1d(n_extra).to(dev)
                model.load_state_dict(torch.load(ckpt, map_location=dev))
                ar = np.arange(len(sub))
                for kind, lv in conds:
                    k = ckey(kind, lv)
                    feats = None
                    if m == "fuse":
                        feats = ((tangent_features(al.transform_test(ncovs[k]), refs, "whole+bands") - fm) / fsd
                                 ).astype(np.float32)
                    record(m, kind, lv, predict(model, noisy[k], ar, Ysub, Msub, feats, mu, sd, dev))

            pd.DataFrame(rows).to_csv(out_csv, index=False)
            done = pd.DataFrame(rows)
            last = done[(done.test_source == ts) & (done.seed == seed)]
            summ = last[last.level.isin([0.0, 0.3, 1.0])].pivot_table(
                index="model", columns=["kind", "level"], values="macro_auroc").round(3)
            print(f"\n[{ts} | seed {seed}]  累计 {(time.time() - t0) / 60:.1f} 分钟\n{summ.to_string()}", flush=True)
    pool.close()

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    tab = df.groupby(["model", "kind", "level"]).macro_auroc.mean().unstack(["kind", "level"]).round(4)
    print("\n四源 × 种子平均：\n" + tab.to_string())
    print(f"已保存：{out_csv}")


if __name__ == "__main__":
    main()
