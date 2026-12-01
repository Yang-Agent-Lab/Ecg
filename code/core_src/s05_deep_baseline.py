"""第 5 步：深度对照模型（需要 PyTorch，建议 GPU；Kaggle / Colab 免费 GPU 即可）。

  --model cnn      1D ResNet 基线（同一 LOSO 划分、同一标签掩码）
  --model cnn_aug  1D ResNet + 训练时高斯噪声增强（每个样本以 0.5 概率加 σ~U(0, 0.3) mV 噪声），抗噪对照
  --model coral    1D ResNet + Deep CORAL（训练源两两之间对齐池化特征的协方差，深度域泛化对照）
  --model fuse     1D ResNet 嵌入 + 黎曼切空间特征拼接后再分类

用法：
  python s05_deep_baseline.py --model cnn  --test_source Georgia --seed 42
  python s05_deep_baseline.py --model fuse --variant test_rc --featset whole+bands --test_source Georgia --seed 42

注意：本脚本未在打包环境中运行过（该环境无 PyTorch），首次使用请先用 --epochs 1 --limit 2000 冒烟测试。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C
from features import covs_for_indices
from pipeline import Aligner, drop_degenerate, evaluate, make_split, tangent_features


# ================================================================ 模型
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        nn.init.zeros_(self.b2.weight)   # 残差分支初始≈0
        self.sc = nn.Identity() if (cin == cout and stride == 1) else nn.Sequential(
            nn.AvgPool1d(stride, stride, ceil_mode=True), nn.Conv1d(cin, cout, 1, bias=False),
            nn.BatchNorm1d(cout))

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.sc(x))


class ResNet1d(nn.Module):
    def __init__(self, n_extra=0, width=(64, 128, 256, 256), depth=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, width[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(width[0]), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        layers, cin = [], width[0]
        for i, (w, d) in enumerate(zip(width, depth)):
            for j in range(d):
                layers.append(Block(cin, w, 2 if (j == 0 and i > 0) else 1))
                cin = w
        self.body = nn.Sequential(*layers)
        self.extra = nn.Sequential(nn.Linear(n_extra, 128), nn.ReLU()) if n_extra else None
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(cin + (128 if n_extra else 0), C.N_CLASSES))

    def forward(self, x, extra=None, return_feat=False):
        h = self.body(self.stem(x)).mean(-1)
        z = torch.cat([h, self.extra(extra)], 1) if self.extra is not None else h
        out = self.head(z)
        return (out, h) if return_feat else out


def coral_loss(h, d):
    """Deep CORAL（Sun & Saenko 2016）的多源版本：批内各训练源的特征协方差两两对齐。

    h: (b, k) 池化后的 CNN 特征；d: (b,) 训练源编号。每个源至少 2 个样本才参与。
    """
    h = h.float()
    k = h.shape[1]
    covs = []
    for s in torch.unique(d):
        hs = h[d == s]
        if len(hs) < 2:
            continue
        hs = hs - hs.mean(0, keepdim=True)
        covs.append(hs.T @ hs / (len(hs) - 1))
    if len(covs) < 2:
        return h.new_zeros(())
    loss, n = h.new_zeros(()), 0
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            loss = loss + ((covs[i] - covs[j]) ** 2).sum() / (4 * k * k)
            n += 1
    return loss / n


# ================================================================ 数据
def load_X(path):
    """优先把 X 整个读进内存（约 4.2 GB），读不下再退回 memmap。"""
    try:
        X = np.load(path)
        print(f"X 已载入内存：{X.nbytes / 1e9:.1f} GB")
    except MemoryError:
        X = np.load(path, mmap_mode="r")
        print("[提示] 内存不足，改用 memmap 逐批读取（会慢一些）")
    return X


def batches(X, idx, Y, Mk, feats, bs, shuffle, rng):
    """手写批迭代器（不用多进程 DataLoader，Windows 下更稳）。

    产出 numpy 数组：x (b,12,T) float32, f (b,D) 或 None, y, m (b,C)。
    """
    order = rng.permutation(len(idx)) if shuffle else np.arange(len(idx))
    stop = len(order) - (len(order) % bs if shuffle else 0)
    for a in range(0, stop, bs):
        pos = np.sort(order[a:a + bs])           # 排序后读 memmap 更快
        ii = idx[pos]
        yield (np.asarray(X[ii], dtype=np.float32),
               None if feats is None else feats[pos],
               Y[ii].astype(np.float32), Mk[ii].astype(np.float32), ii)


def to_dev(x, f, y, m, mu, sd, dev, augment=False, noise_max=0.0):
    x = torch.from_numpy(x).to(dev, non_blocking=True)
    if noise_max > 0:  # 噪声增强：加在标准化之前，单位 mV
        sig = torch.rand(x.shape[0], 1, 1, device=dev) * noise_max
        sig = sig * (torch.rand(x.shape[0], 1, 1, device=dev) < 0.5)
        x = x + torch.randn_like(x) * sig
    x = (x - mu) / sd
    if augment:  # 轻量增强：整批随机平移 ±2 点
        x = torch.roll(x, int(np.random.randint(-2, 3)), dims=2)
    f = None if f is None else torch.from_numpy(f).to(dev)
    return x, f, torch.from_numpy(y).to(dev), torch.from_numpy(m).to(dev)


def masked_bce(logits, y, m):
    l = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * m
    return l.sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def predict(model, X, idx, Y, Mk, feats, mu, sd, dev, bs=512):
    model.eval()
    out = []
    for xb, fb, yb, mb, _ in batches(X, idx, Y, Mk, feats, bs, False, None):
        x, f, _, _ = to_dev(xb, fb, yb, mb, mu, sd, dev)
        with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
            out.append(torch.sigmoid(model(x, f).float()).cpu().numpy())
    return np.concatenate(out)


def macro_auc(P, Y, M):
    r = evaluate(P, Y, M, np.full(C.N_CLASSES, 0.5))
    return np.mean([x["auroc"] for x in r]) if r else 0.0


def f1_thresholds(P, Y, M):
    from sklearn.metrics import f1_score
    th = np.full(C.N_CLASSES, 0.5)
    for c in range(C.N_CLASSES):
        m = M[:, c] == 1
        if m.sum() and len(np.unique(Y[m, c])) == 2:
            g = np.linspace(0.05, 0.95, 19)
            th[c] = g[int(np.argmax([f1_score(Y[m, c], P[m, c] >= t, zero_division=0) for t in g]))]
    return th


# ================================================================ 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "cnn_aug", "coral", "fuse"], default="cnn")
    ap.add_argument("--noise_aug_max", type=float, default=0.3)
    ap.add_argument("--coral_lambda", type=float, default=1.0)
    ap.add_argument("--variant", default="train_rc")
    ap.add_argument("--featset", default="whole+bands")
    ap.add_argument("--test_source", required=True, choices=C.SOURCE_NAMES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0, help="冒烟测试：每个划分最多取多少条")
    ap.add_argument("--noise_sigmas", nargs="+", type=float, default=[0.0, 0.3])
    ap.add_argument("--n_sub_noise", type=int, default=1000)
    ap.add_argument("--proc", default=str(C.PROC_DIR))
    ap.add_argument("--out", default=str(C.RESULT_DIR / "deep"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print(f"使用 CPU 训练，线程数 {torch.get_num_threads()}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(f"{args.proc}/meta.csv")
    X = load_X(f"{args.proc}/X.npy")
    Y, Mk = np.load(f"{args.proc}/Y.npy"), np.load(f"{args.proc}/M.npy")
    meta = drop_degenerate(meta, np.load(f"{args.proc}/covs.npy"))
    tr, va, te = make_split(meta, args.test_source, args.seed)
    dom = pd.factorize(meta.source)[0].astype(np.int64)        # 训练源编号（CORAL 用）
    if args.limit:
        rng = np.random.default_rng(args.seed)
        tr, va, te = (np.sort(rng.choice(a, min(len(a), args.limit), replace=False)) for a in (tr, va, te))

    # 逐导联归一化统计量只用训练集
    samp = np.asarray(X[np.sort(np.random.default_rng(0).choice(tr, min(len(tr), 5000), replace=False))])
    mu_np = samp.mean(axis=(0, 2), keepdims=True)[0].astype(np.float32)   # (12,1)
    sd_np = (samp.std(axis=(0, 2), keepdims=True)[0] + 1e-6).astype(np.float32)
    mu, sd = torch.from_numpy(mu_np).to(dev), torch.from_numpy(sd_np).to(dev)

    feats = {"tr": None, "va": None, "te": None}
    use_extra = args.model == "fuse"
    if use_extra:
        covs = np.load(f"{args.proc}/covs.npy")
        src = meta.source.values
        al = Aligner(args.variant, seed=args.seed).fit(covs[tr], src[tr])
        refs = al.refs(covs.shape[-1])
        Ftr = tangent_features(al.transform_train(covs[tr], src[tr]), refs, args.featset)
        Fva = tangent_features(al.transform_train(covs[va], src[va]), refs, args.featset)
        Fte = tangent_features(al.transform_test(covs[te]), refs, args.featset)
        fm, fs = Ftr.mean(0), Ftr.std(0) + 1e-6
        feats = {k: ((v - fm) / fs).astype(np.float32) for k, v in zip(("tr", "va", "te"), (Ftr, Fva, Fte))}
    n_extra = feats["tr"].shape[1] if use_extra else 0

    rng = np.random.default_rng(args.seed)
    steps = len(tr) // args.bs
    model = ResNet1d(n_extra).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, epochs=args.epochs, steps_per_epoch=steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
    tag = f"{args.model}_{args.variant if use_extra else 'na'}_{args.featset if use_extra else 'na'}_{args.test_source}_s{args.seed}"
    best, bad, ckpt = -1, 0, out / f"{tag}.pt"
    print(f"设备 {dev}；训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}；每轮 {steps} 步")
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for xb, fb, yb, mb, ib in batches(X, tr, Y, Mk, feats["tr"], args.bs, True, rng):
            x, f, y, m = to_dev(xb, fb, yb, mb, mu, sd, dev, augment=True,
                                noise_max=args.noise_aug_max if args.model == "cnn_aug" else 0.0)
            with torch.autocast(device_type="cuda", enabled=(dev == "cuda")):
                logits, hfeat = model(x, f, return_feat=True)
            loss = masked_bce(logits.float(), y, m)
            if args.model == "coral":
                loss = loss + args.coral_lambda * coral_loss(hfeat, torch.from_numpy(dom[ib]).to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        auc = macro_auc(predict(model, X, va, Y, Mk, feats["va"], mu, sd, dev), Y[va], Mk[va])
        print(f"ep {ep:02d} loss {tot / max(steps, 1):.4f} val-AUROC {auc:.4f} ({time.time() - t0:.0f}s)", flush=True)
        print(json.dumps({'event': 'epoch_end', 'epoch': ep + 1, 'loss': tot / max(steps, 1), 'lr': float(opt.param_groups[0]['lr']), 'val_AUROC': float(auc), 'elapsed': time.time() - t0}), flush=True)
        if auc > best:
            best, bad = auc, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                break

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    th = f1_thresholds(predict(model, X, va, Y, Mk, feats["va"], mu, sd, dev), Y[va], Mk[va])
    P = predict(model, X, te, Y, Mk, feats["te"], mu, sd, dev)
    rows = [dict(test_source=args.test_source, seed=args.seed, variant=f"deep_{args.model}",
                 featset=args.featset if use_extra else "raw", **r) for r in evaluate(P, Y[te], Mk[te], th)]
    pd.DataFrame(rows).to_csv(out / f"{tag}_per_class.csv", index=False)
    res = {"model": args.model, "variant": args.variant if use_extra else "na",
           "featset": args.featset if use_extra else "na", "test_source": args.test_source, "seed": args.seed,
           "macro_auroc": float(np.mean([r["auroc"] for r in rows])),
           "macro_f1": float(np.mean([r["f1"] for r in rows])), "best_val_auroc": float(best)}

    # 噪声鲁棒性（与 E4 同一设定：mV 单位高斯噪声加在原始信号上）
    rng = np.random.default_rng(args.seed)
    sub = te if len(te) <= args.n_sub_noise else np.sort(rng.choice(te, args.n_sub_noise, replace=False))
    for sigma in args.noise_sigmas:
        Xs = np.asarray(X[sub]).copy()
        for k, i in enumerate(sub):
            vl = int(meta.valid_len.values[i])
            Xs[k, :, :vl] += rng.normal(0, sigma, size=(12, vl)).astype(np.float32)
        fsub = None
        if use_extra:
            cn, _ = covs_for_indices(Xs, meta.valid_len.values[sub], np.arange(len(sub)))  # 噪声已加在 Xs 上
            fsub = ((tangent_features(al.transform_test(cn), refs, args.featset) - fm) / fs).astype(np.float32)
        ar = np.arange(len(sub))
        P_n = predict(model, Xs, ar, Y[sub], Mk[sub], fsub, mu, sd, dev)
        res[f"noise_{sigma}"] = macro_auc(P_n, Y[sub], Mk[sub])
    (out / f"{tag}_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
