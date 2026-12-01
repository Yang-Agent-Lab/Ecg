"""BSPC 补充实验（CPU）一键运行：显著性检验 → 消融协方差 → 消融拟合 → 导联/波段重要性与计算成本 → 打包。

每步完成后写 logs/.done_bspc_<步骤>；中断后重新运行会跳过已完成步骤。日志：logs/run_bspc_cpu.log
用法：python run_bspc_cpu.py            python run_bspc_cpu.py --from ablation_fit
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "experiments" / "tracking" / "logs"
LOG = LOG_DIR / "run_bspc_cpu.log"
WORKERS = str(max(1, min(8, (os.cpu_count() or 2) - 1)))

STEPS = [
    ("bootstrap", "配对 bootstrap 显著性检验", ["s06_bootstrap.py", "--B", "1000", "--workers", WORKERS]),
    ("ablation_covs", "计算消融所需的协方差（6 组）", ["s07_ablation.py", "--stage", "covs", "--workers", WORKERS]),
    ("ablation_fit", "消融实验拟合（11 种 × 4 源 × 3 种子）", ["s07_ablation.py", "--stage", "fit", "--workers", WORKERS]),
    ("importance", "train_rc 导联重要性、分波段重要性、计算成本", ["s08_importance_cost.py", "--workers", WORKERS]),
]


def log(msg, fh):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def run_step(cmd, fh):
    # 每个进程单线程 BLAS，避免多进程 × 多线程互相抢占
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args = [str(ROOT / "src" / cmd[0]), *cmd[1:]] if cmd[0].endswith(".py") else cmd
    p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        fh.write(line)
        fh.flush()
    return p.wait()


def bundle():
    out = ROOT / "results_bspc.zip"
    names = ["bootstrap_tests.csv", "ablation_per_class.csv", "ablation_summary.csv",
             "importance_leadpair_train_rc.npy", "importance_top_pairs_train_rc.csv",
             "importance_band_share.csv", "cost.csv"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            p = ROOT / "models" / "outputs" / n
            if p.exists():
                z.write(p, p.relative_to(ROOT))
        for p in (ROOT / "reports" / "figures").glob("e5_*_train_rc.*"):
            z.write(p, p.relative_to(ROOT))
        for p in (ROOT / "reports" / "figures").glob("e5_band_share.*"):
            z.write(p, p.relative_to(ROOT))
        if LOG.exists():
            z.write(LOG, LOG.relative_to(ROOT))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=[s[0] for s in STEPS])
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.start:
        names = [s[0] for s in STEPS]
        for n in names[names.index(args.start):]:
            (LOG_DIR / f".done_bspc_{n}").unlink(missing_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        log(f"开始 BSPC 补充实验（{WORKERS} 个工作进程）", fh)
        for name, desc, cmd in STEPS:
            mark = LOG_DIR / f".done_bspc_{name}"
            if mark.exists():
                log(f"跳过 {name}（已完成）：{desc}", fh)
                continue
            log(f"==== {name}：{desc} ====", fh)
            t0 = time.time()
            rc = run_step(cmd, fh)
            if rc != 0:
                log(f"[失败] {name} 退出码 {rc}。重新运行 run_bspc_cpu.bat 会从这一步继续。", fh)
                sys.exit(rc)
            mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"完成 {name}，用时 {(time.time() - t0) / 60:.1f} 分钟", fh)
        log(f"全部完成。结果已打包：{bundle()}", fh)


if __name__ == "__main__":
    main()
