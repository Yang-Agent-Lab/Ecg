"""s05 一键运行：检测 GPU → 安装匹配的 PyTorch → 冒烟测试 → 正式训练 → 汇总对比表。

每个 (模型, 测试源, 种子) 跑完会写 results/deep/*_summary.json；重新运行会跳过已完成的组合。
日志：logs/run_s05.log

用法：python run_s05.py                 # 默认种子 42，4 个测试源 × {cnn, coral, fuse}
      python run_s05.py --seeds 42 52 62
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "experiments" / "tracking" / "logs" / "run_s05.log"
SOURCES = ["Georgia", "CPSC", "Chapman-Ningbo", "PTB-XL"]
FUSE_ARGS = ["--variant", "train_rc", "--featset", "whole+bands"]


def log(msg, fh):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def run(cmd, fh, cwd=ROOT):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        fh.write(line)
        fh.flush()
    return p.wait()


def driver_cuda_version():
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None, ""
    m = re.search(r"CUDA Version:\s*([\d.]+)", out)
    gpu = re.search(r"\|\s+\d+\s+(NVIDIA[^|]*?)\s{2,}", out)
    return (float(m.group(1)) if m else None), (gpu.group(1).strip() if gpu else "")


def torch_cuda_ok():
    code = "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 3)"
    return subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0


def torch_importable():
    return subprocess.run([sys.executable, "-c", "import torch"], capture_output=True).returncode == 0


def install_torch_cpu(fh):
    pip = [sys.executable, "-m", "pip", "install", "--upgrade", "torch"]
    for extra in (["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"],
                  ["--index-url", "https://download.pytorch.org/whl/cpu"]):
        log(f"安装 PyTorch CPU 版（来源 {extra[1]}）…", fh)
        if run(pip + extra, fh) == 0 and torch_importable():
            log("PyTorch CPU 版安装成功", fh)
            return True
    return False


def install_torch(cuda_ver, fh):
    tags = [t for t, v in (("cu130", 13.0), ("cu128", 12.8), ("cu126", 12.6), ("cu118", 11.8)) if cuda_ver >= v]
    pip = [sys.executable, "-m", "pip", "install", "--upgrade", "torch"]
    for tag in tags:
        for extra in (["--index-url", f"https://download.pytorch.org/whl/{tag}"],
                      ["-f", f"https://mirrors.aliyun.com/pytorch-wheels/{tag}/"]):
            log(f"安装 PyTorch（{tag}，来源 {extra[1]}），文件约 2–3 GB，请耐心等待…", fh)
            if run(pip + extra, fh) == 0 and torch_cuda_ok():
                log(f"PyTorch 安装成功（{tag}）", fh)
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--models", nargs="+", default=["cnn", "coral", "fuse"])
    ap.add_argument("--skip_smoke", action="store_true")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto：有 NVIDIA 显卡用 GPU；否则逻辑核数 >= 24 时用 CPU，不足则停止")
    ap.add_argument("--cpu_epochs", type=int, default=25)
    ap.add_argument("--cpu_patience", type=int, default=5)
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    out = ROOT / "models" / "outputs" / "deep"

    with open(LOG, "a", encoding="utf-8") as fh:
        log(f"开始 s05（Python {sys.version.split()[0]}）", fh)

        # 1. 设备与 PyTorch
        cuda_ver, gpu = driver_cuda_version() if args.device != "cpu" else (None, "")
        ncpu = os.cpu_count() or 1
        if cuda_ver is not None:
            device = "cuda"
            log(f"检测到显卡：{gpu or '未知型号'}，驱动支持 CUDA {cuda_ver}", fh)
            if not torch_cuda_ok():
                if not install_torch(cuda_ver, fh):
                    log("[停止] PyTorch 安装失败或无法使用 GPU。请把 logs\\run_s05.log 发给 Claude。", fh)
                    sys.exit(3)
            else:
                log("PyTorch（GPU 版）已就绪", fh)
        elif args.device == "cpu" or ncpu >= 24:
            device = "cpu"
            log(f"没有 NVIDIA 显卡，使用 CPU 训练（{ncpu} 个逻辑处理器）", fh)
            if not torch_importable() and not install_torch_cpu(fh):
                log("[停止] PyTorch 安装失败。请把 logs\\run_s05.log 发给 Claude。", fh)
                sys.exit(3)
        else:
            log(f"[停止] 没有 NVIDIA 显卡，且 CPU 只有 {ncpu} 个逻辑处理器，训练会非常慢。"
                "建议改用 Kaggle；如果仍想用 CPU，运行 run_s05.bat --device cpu", fh)
            sys.exit(2)
        extra_train = (["--epochs", str(args.cpu_epochs), "--patience", str(args.cpu_patience)]
                       if device == "cpu" else [])

        # 2. 冒烟测试
        base = [sys.executable, str(ROOT / "src" / "s05_deep_baseline.py")]
        if not args.skip_smoke and not (ROOT / "experiments" / "tracking" / "logs" / ".done_s05_smoke").exists():
            log("冒烟测试：fuse 模型，Georgia，1 轮，每个划分 2000 条", fh)
            t_smoke = time.time()
            rc = run(base + ["--model", "fuse", *FUSE_ARGS, "--test_source", "Georgia", "--epochs", "1",
                             "--limit", "2000", "--out", str(ROOT / "models" / "outputs" / "deep_smoke")], fh)
            ep_line = [l for l in LOG.read_text(encoding="utf-8").splitlines() if l.startswith("ep 00")]
            if rc == 0 and "coral" in args.models:
                log("冒烟测试：coral 模型，Georgia，1 轮，每个划分 2000 条", fh)
                rc = run(base + ["--model", "coral", "--test_source", "Georgia", "--epochs", "1",
                                 "--limit", "2000", "--out", str(ROOT / "models" / "outputs" / "deep_smoke")], fh)
            if rc != 0:
                log("[停止] 冒烟测试失败。请把上面的报错（或 logs\\run_s05.log）发给 Claude。", fh)
                sys.exit(rc)
            (ROOT / "experiments" / "tracking" / "logs" / ".done_s05_smoke").write_text("ok")
            log("冒烟测试通过", fh)
            m = re.search(r"\((\d+)s\)", ep_line[-1]) if ep_line else None
            if m:
                sec_full_epoch = int(m.group(1)) / 2000 * 66000 * 1.1   # 训练集约 6.6 万条，+10% 验证开销
                n_ep = args.cpu_epochs if device == "cpu" else 40
                est_h = sec_full_epoch * n_ep * 0.7 * len(args.seeds) * 4 * len(args.models) / 3600
                log(f"速度估计：完整数据每轮约 {sec_full_epoch / 60:.1f} 分钟；"
                    f"全部 {len(args.seeds) * 4 * len(args.models)} 组预计约 {est_h:.0f} 小时"
                    f"（按早停平均跑满 70% 轮数估算）", fh)

        # 3. 正式运行
        jobs = [(m, s, seed) for seed in args.seeds for s in SOURCES for m in args.models]
        for k, (model, src, seed) in enumerate(jobs, 1):
            tag = (f"{model}_train_rc_whole+bands_{src}_s{seed}" if model == "fuse"
                   else f"{model}_na_na_{src}_s{seed}")
            if (out / f"{tag}_summary.json").exists():
                log(f"[{k}/{len(jobs)}] 跳过 {tag}（已完成）", fh)
                continue
            log(f"[{k}/{len(jobs)}] 训练 {tag}", fh)
            t0 = time.time()
            cmd = base + ["--model", model, "--test_source", src, "--seed", str(seed)] + extra_train
            if model == "fuse":
                cmd += FUSE_ARGS
            rc = run(cmd, fh)
            if rc != 0:
                log(f"[停止] {tag} 失败，退出码 {rc}。重新运行会从这里继续。", fh)
                sys.exit(rc)
            log(f"完成 {tag}，用时 {(time.time() - t0) / 60:.1f} 分钟", fh)

        # 4. 汇总
        import pandas as pd
        rows = [json.loads(p.read_text()) for p in sorted(out.glob("*_summary.json"))]
        df = pd.DataFrame(rows)
        df.to_csv(ROOT / "models" / "outputs" / "deep_summary.csv", index=False)
        lr = pd.read_csv(ROOT / "models" / "outputs" / "loso_summary.csv")
        lr = lr[(lr.variant == "train_rc") & (lr.featset == "whole+bands") & (lr.test_source != "Mean(4 sources)")]
        comp = df.groupby(["test_source", "model"]).macro_auroc.mean().unstack()
        comp["riemann_LR"] = lr.set_index("test_source").auroc_mean
        comp.loc["Mean"] = comp.mean()
        comp.round(4).to_csv(ROOT / "models" / "outputs" / "deep_vs_riemann.csv")
        log("汇总（宏平均 AUROC）：\n" + comp.round(4).to_string(), fh)
        log("全部完成", fh)


if __name__ == "__main__":
    main()
