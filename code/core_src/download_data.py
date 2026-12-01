"""从 PhysioNet 下载 Challenge-2021 训练集中需要的 6 个子目录 + PTB-XL 患者表。

- 断点续传：已下载的文件跳过；中断后重新运行即可继续
- 多线程，失败自动重试
- 只用 Python 标准库；会自动使用 Windows 系统代理设置

用法：python download_data.py [--out data/raw] [--threads 16]
"""
import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
PTBXL_CSV = "https://physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
SUBDIRS = ["ptb-xl", "chapman_shaoxing", "ningbo", "georgia", "cpsc_2018", "cpsc_2018_extra"]
NEED_GB = 17
MAX_TRANSIENT_FAILURES = 100   # 网络类失败少于此数时只警告、继续后续步骤


class NotOnServer(Exception):
    """服务器上没有该文件（HTTP 404）：RECORDS 里列了但实际不存在的记录。"""


def fetch(url, retries=6, timeout=60):
    err = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "riemann-ecg-downloader/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise NotOnServer(url) from None
            err = e
            time.sleep(min(2 ** k, 30))
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(min(2 ** k, 30))
    raise RuntimeError(f"下载失败 {url}: {err!r}")


def fetch_to(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = fetch(url)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return len(data)


def list_lines(url):
    return [l.strip() for l in fetch(url).decode("utf-8", "ignore").splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "raw"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--base", default=BASE, help="镜像地址（一般不用改）")
    ap.add_argument("--subdirs", nargs="+", default=SUBDIRS)
    ap.add_argument("--skip_ptbxl_csv", action="store_true")
    ap.add_argument("--headers_only", action="store_true", help="只下载 .hea 头文件（重新打标签用，约 90 MB）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    print(f"目标目录 {out}，剩余空间 {free_gb:.1f} GB")
    if free_gb < NEED_GB and not args.headers_only:
        print(f"[警告] 建议至少预留 {NEED_GB} GB（原始数据约 11 GB + 预处理约 4.5 GB）")

    if not args.skip_ptbxl_csv:
        fetch_to(PTBXL_CSV, out / "ptbxl_database.csv")
        print("ptbxl_database.csv 已就绪")

    # 1. 组目录列表
    groups = [g for g in list_lines(args.base + "RECORDS")
              if any(g.startswith(f"training/{sd}/") for sd in args.subdirs)]
    print(f"共 {len(groups)} 个组目录，正在读取记录列表…")

    # 2. 每组的记录名
    files = []
    with ThreadPoolExecutor(args.threads) as ex:
        futs = {ex.submit(list_lines, args.base + g + "RECORDS"): g for g in groups}
        for f in as_completed(futs):
            g = futs[f]
            for rec in f.result():
                for ext in ((".hea",) if args.headers_only else (".hea", ".mat")):
                    rel = g + rec + ext
                    files.append((args.base + rel, out / rel))
    missing_log = out / "missing_on_server.txt"
    known_missing = set(missing_log.read_text(encoding="utf-8").split()) if missing_log.exists() else set()
    todo = [(u, d) for u, d in files
            if not (d.exists() and d.stat().st_size > 0) and u not in known_missing]
    print(f"共 {len(files) // 2} 条记录（{len(files)} 个文件），待下载 {len(todo)} 个")

    # 3. 下载
    t0, done, nbytes, failed, missing = time.time(), 0, 0, [], []
    with ThreadPoolExecutor(args.threads) as ex:
        futs = {ex.submit(fetch_to, u, d): u for u, d in todo}
        for f in as_completed(futs):
            try:
                nbytes += f.result()
            except NotOnServer:
                missing.append(futs[f])
            except Exception as e:  # noqa: BLE001
                failed.append((futs[f], repr(e)))
            done += 1
            if done % 1000 == 0 or done == len(todo):
                el = time.time() - t0
                rate = nbytes / 1e6 / max(el, 1e-6)
                eta = (len(todo) - done) * el / done / 60
                print(f"  {done}/{len(todo)}  {nbytes / 1e9:.2f} GB  {rate:.1f} MB/s  剩余约 {eta:.0f} 分钟",
                      flush=True)

    if missing:
        known_missing.update(missing)
        missing_log.write_text("\n".join(sorted(known_missing)), encoding="utf-8")
    if known_missing:
        n_rec = len({u.rsplit(".", 1)[0] for u in known_missing})
        print(f"[说明] {n_rec} 条记录在 PhysioNet 上不存在（RECORDS 列了但文件 404），已跳过，"
              f"清单见 {missing_log}。论文中按实际可用记录数报告即可。")

    flog = out / "download_failed.txt"
    if failed:
        flog.write_text("\n".join(f"{u}\t{e}" for u, e in failed), encoding="utf-8")
        if len(failed) > MAX_TRANSIENT_FAILURES:
            print(f"[错误] {len(failed)} 个文件因网络问题下载失败（见 {flog}），请检查网络后重新运行")
            sys.exit(1)
        print(f"[警告] {len(failed)} 个文件因网络问题下载失败（见 {flog}），数量很少，继续后续步骤；"
              f"以后单独运行 download_data.py 可补下")
    elif flog.exists():
        flog.unlink()
    print("下载完成")


if __name__ == "__main__":
    main()
