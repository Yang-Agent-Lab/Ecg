"""第一轮修订实验（CPU）一键运行：
  1 安装 neurokit2（R 波参考检测器）
  2 按患者整组重抽样的 bootstrap（B = 10,000）
  3 等维分窗对照的协方差 → 4 对照拟合 → 5 R 波定位质量
  6 可解释性：原始导联空间积分梯度、ROAR 忠实性检验、跨折稳定性
每步完成后写 logs/.done_r1_<步骤>；中断后重新运行会跳过已完成步骤。日志：logs/run_round1.log
用法：python run_round1.py            python run_round1.py --from interpret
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
LOG = LOG_DIR / "run_round1.log"
WORKERS = str(max(1, min(8, (os.cpu_count() or 2) - 1)))

STEPS = [
    ("deps", "安装 neurokit2", ["-m", "pip", "install", "neurokit2", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]),
    ("cluster_boot", "按患者整组重抽样的 bootstrap（B=10000）",
     ["s14_cluster_bootstrap.py", "--B", "10000", "--workers", WORKERS]),
    ("control_covs", "等维分窗对照的协方差（3 组）", ["s13_controls.py", "--stage", "covs", "--workers", WORKERS]),
    ("control_fit", "对照实验拟合（5 种 × 4 源 × 3 种子）", ["s13_controls.py", "--stage", "fit", "--workers", WORKERS]),
    ("rpeaks", "R 波定位质量（每源 500 条）", ["s13_controls.py", "--stage", "rpeaks", "--workers", WORKERS]),
    ("interpret", "原始导联空间归因 + ROAR + 稳定性（约 1 小时）", ["s12_interpret.py", "--workers", WORKERS]),
]


def log(msg, fh):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def run_step(cmd, fh):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args = [str(ROOT / "src" / cmd[0]), *cmd[1:]] if cmd[0].endswith(".py") else cmd
    p = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        sys.stdout.write(line)
        sys.stdout.flush()
        fh.write(line)
        fh.flush()
    return p.wait()


def bundle():
    out = ROOT / "results_round1.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        files = [ROOT / "models" / "outputs" / "bootstrap_cluster_tests.csv"]
        files += list((ROOT / "models" / "outputs" / "controls").glob("*.csv"))
        files += list((ROOT / "models" / "outputs" / "interpret_v2").glob("*"))
        files += [p for p in (ROOT / "reports" / "figures" / "journal").glob("*") if p.stem in ("fig4_raw_leadpair", "fig5_raw_band", "figR_roar")]
        files += [LOG]
        for p in files:
            if p.exists() and p.is_file():
                z.write(p, p.relative_to(ROOT))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=[s[0] for s in STEPS])
    args = ap.parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.start:
        names = [s[0] for s in STEPS]
        for n in names[names.index(args.start):]:
            (LOG_DIR / f".done_r1_{n}").unlink(missing_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        log(f"开始第一轮修订实验（{WORKERS} 个工作进程）", fh)
        for name, desc, cmd in STEPS:
            mark = LOG_DIR / f".done_r1_{name}"
            if mark.exists():
                log(f"跳过 {name}（已完成）：{desc}", fh)
                continue
            log(f"==== {name}：{desc} ====", fh)
            t0 = time.time()
            rc = run_step(cmd, fh)
            if rc != 0 and name == "deps":
                log("清华源安装失败，改用默认源重试", fh)
                rc = run_step(["-m", "pip", "install", "neurokit2"], fh)
            if rc != 0:
                log(f"[失败] {name} 退出码 {rc}。请把 logs\\run_round1.log 发给 Claude；重新运行会从这一步继续。", fh)
                sys.exit(rc)
            mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"完成 {name}，用时 {(time.time() - t0) / 60:.1f} 分钟", fh)
        log(f"全部完成。结果已打包：{bundle()}", fh)


if __name__ == "__main__":
    main()
