"""Plan or copy source to $HOME/Ecg/riemann-ecg using plain ssh yxz.

Default: print a plan without connecting. --sync: initial copy, preserving any
conflicting existing files. No data download, dependency install or training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REMOTE = r'''
import hashlib, importlib.util, io, json, sys, tarfile
from pathlib import Path, PurePosixPath
base = Path.home() / "Ecg"
root = base / "riemann-ecg"
if base.is_symlink() or root.is_symlink():
    raise SystemExit("Refusing a symlink destination")
archive_bytes = sys.stdin.buffer.read(32 * 1024 * 1024 + 1)
if len(archive_bytes) > 32 * 1024 * 1024:
    raise SystemExit("Source archive exceeds 32 MiB")
with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as archive:
    payload = {}
    for member in archive.getmembers():
        name = PurePosixPath(member.name)
        if not member.isfile() or name.is_absolute() or ".." in name.parts:
            raise SystemExit("Unsafe archive member")
        if str(name) in payload:
            raise SystemExit("Duplicate archive member")
        payload[str(name)] = archive.extractfile(member).read()
manifest = json.loads(payload["SOURCE_MANIFEST.json"])
if set(payload) != set(manifest["files"]) | {"SOURCE_MANIFEST.json"}:
    raise SystemExit("Manifest member mismatch")
if root.exists() and not (root / "SOURCE_MANIFEST.json").is_file() and any(root.iterdir()):
    raise SystemExit("Destination contains an unmanaged project; preserved")
for name, data in payload.items():
    dest = root / name
    for parent in [dest] + list(dest.parents):
        if parent == Path.home():
            break
        if parent.is_symlink():
            raise SystemExit("Refusing a symlink destination member")
    if name != "SOURCE_MANIFEST.json" and hashlib.sha256(data).hexdigest() != manifest["files"][name]:
        raise SystemExit("Source checksum mismatch")
    if dest.exists() and (not dest.is_file() or dest.read_bytes() != data):
        raise SystemExit("Existing different file preserved: " + name)
root.mkdir(parents=True, exist_ok=True)
created = 0
for name, data in payload.items():
    dest = root / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.open("xb") as handle:
            handle.write(data)
        created += 1
for name in ("data/raw", "data/processed", "models/outputs", "experiments/tracking/logs"):
    directory = root / name
    if directory.is_symlink():
        raise SystemExit("Refusing a symlink runtime directory")
    directory.mkdir(parents=True, exist_ok=True)
verified = all(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
               for name, digest in manifest["files"].items())
print(json.dumps({"status": "source_copied" if verified else "verification_failed",
    "root": str(root), "source_head": manifest["head"], "verified_files": len(manifest["files"]),
    "created_files": created, "python": sys.version.split()[0],
    "dependencies_present": {name: importlib.util.find_spec(name) is not None
                             for name in ("numpy", "scipy", "pandas", "sklearn", "torch")},
    "data_ready": False, "research_training_started": False}, ensure_ascii=False, indent=2))
if not verified:
    raise SystemExit(1)
'''


def build_payload():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    with (ROOT / "docs/path-mapping.tsv").open(newline="", encoding="utf-8") as handle:
        mappings = list(csv.DictReader(handle, delimiter="\t"))
    def current_name(name):
        for row in mappings:
            source, target = row["original_path"], row["current_path"]
            if source.endswith("/**"):
                prefix = source[:-3]
                if name == prefix or name.startswith(prefix + "/"):
                    return target[:-3] + name[len(prefix):]
            elif name == source:
                return target
        return name
    names = {current_name(n) for n in tracked if n}
    names.update(str(p.relative_to(ROOT)) for p in (ROOT / "src/diagnostics").rglob("*")
                 if p.is_file() and p.suffix in {".py", ".md", ".json", ".sh"})
    files = {}
    for name in sorted(names):
        path = ROOT / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Not a regular project file: {name}")
        if any(part in {".git", ".venv", "__pycache__", "data", "results", "logs"} for part in path.relative_to(ROOT).parts):
            raise ValueError(f"Unexpected non-source member: {name}")
        files[name] = path.read_bytes()
    manifest = {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    files["SOURCE_MANIFEST.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    if len(stream.getvalue()) > 32 * 1024 * 1024:
        raise ValueError("Source archive exceeds 32 MiB")
    return manifest, stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--remote-python", default="python3",
                        help="Verified remote Python executable; SSH routes remain unchanged")
    args = parser.parse_args()
    manifest, payload = build_payload()
    if not args.sync:
        print(json.dumps({"status": "plan_only_no_connection", "alias": "yxz",
                          "destination": "$HOME/Ecg/riemann-ecg", "remote_python": args.remote_python,
                          "head": manifest["head"],
                          "source_files": len(manifest["files"]), "archive_bytes": len(payload)}, indent=2))
        return
    try:
        command = shlex.quote(args.remote_python) + " -c " + shlex.quote(REMOTE)
        completed = subprocess.run(["ssh", "yxz", command],
                                   input=payload, capture_output=True, timeout=45)
    except subprocess.TimeoutExpired:
        print(json.dumps({"status": "ssh_timeout", "remote_state": "not_verified"}))
        raise SystemExit(2)
    print(completed.stdout.decode(errors="replace"), end="")
    if completed.returncode:
        print(completed.stderr.decode(errors="replace"), file=sys.stderr, end="")
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
