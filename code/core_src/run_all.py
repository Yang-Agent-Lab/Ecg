"""一键运行：下载 → 预处理 → 协方差 → E1/E2 → E3 → E4 → E5 → 打包结果。

每一步完成后会在 logs/ 下写一个完成标记；中断后重新运行会跳过已完成的步骤。
所有输出同时写入 logs/run_all.log。

用法：python run_all.py              # 全部
      python run_all.py --from s03   # 从某一步重新开始（会覆盖该步及之后的结果）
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
WORKERS = str(max(1, (os.cpu_count() or 2) - 1))

STEPS = [
    ("download", "下载数据（约 11 GB，可断点续传）", ["download_data.py"]),
    ("s01", "预处理与标签映射", ["s01_build_dataset.py", "--workers", WORKERS]),
    ("s02", "计算 8 导联协方差", ["s02_compute_covs.py", "--workers", WORKERS]),
    ("s03", "E1+E2：四折 LOSO（耗时最长）", ["s03_run_loso.py"]),
    ("e3", "E3：域偏移量化", ["s04_analysis.py", "e3"]),
    ("e4", "E4：噪声鲁棒性", ["s04_analysis.py", "e4"]),
    ("e5", "E5：导联对重要性", ["s04_analysis.py", "e5", "--variant", "test_rc"]),
]


def log(msg, fh):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def run_step(cmd, fh):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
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
    out = ROOT / "results_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in ("models/outputs", "reports/figures", "experiments/tracking/logs"):
            for f in (ROOT / d).rglob("*"):
                if f.is_file() and f.suffix != ".pt":
                    z.write(f, f.relative_to(ROOT))
        for f in ("label_stats.csv", "cov_info.csv", "failed.csv"):
            p = ROOT / "data" / "processed" / f
            if p.exists():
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
            (LOG_DIR / f".done_{n}").unlink(missing_ok=True)

    with open(LOG_DIR / "run_all.log", "a", encoding="utf-8") as fh:
        log(f"开始（Python {sys.version.split()[0]}，{WORKERS} 个工作进程）", fh)
        for name, desc, cmd in STEPS:
            mark = LOG_DIR / f".done_{name}"
            if mark.exists():
                log(f"跳过 {name}（已完成）：{desc}", fh)
                continue
            log(f"==== {name}：{desc} ====", fh)
            t0 = time.time()
            rc = run_step(cmd, fh)
            if rc != 0:
                log(f"[失败] {name} 退出码 {rc}。查看上面的报错；修复后重新运行 run_all.bat 会从这一步继续。", fh)
                sys.exit(rc)
            mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"完成 {name}，用时 {(time.time() - t0) / 60:.1f} 分钟", fh)
        z = bundle()
        log(f"全部完成。结果已打包：{z}", fh)


if __name__ == "__main__":
    main()
