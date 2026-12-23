#!/usr/bin/env python3
"""两条故障扫描共用的 NPU 采集前置入口；仅干净 main 可快进，不写编目。"""
import argparse
from pathlib import Path
import subprocess

PROFILE = Path("/root/.hermes/profiles/third")
WORKSPACE = Path("/workspace")
SHARED = PROFILE / "scripts" / "fault_scan_sources"
CACHE = PROFILE / "cache" / "fault_scan_sources"


def preflight(repo):
    helper = Path(__file__).resolve().parents[2] / "fault_sync_main.sh"
    lock = subprocess.check_output(["git", "rev-parse", "--git-path", "fault-catalog.lock"],
                                   cwd=repo, text=True, timeout=10).strip()
    proc = subprocess.run(["flock", "-n", lock, "bash", str(helper)], cwd=repo,
                          text=True, capture_output=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or f"BLOCKED: {repo}: catalog lock busy")


def check_registry(repo, scope):
    upstream = repo / "tools" / "scan" / ("npu/sources.json" if scope == "inference" else "npu_sources.json")
    deployed = SHARED / "sources.json"
    try:
        if upstream.read_bytes() != deployed.read_bytes():
            raise RuntimeError(f"BLOCKED: NPU registry mismatch: {upstream} != {deployed}")
    except OSError as exc:
        raise RuntimeError(f"BLOCKED: cannot read NPU registry: {exc}") from exc


def collector_command(scope):
    return ["/usr/bin/python3", str(SHARED / "collect.py"), "--scope", scope,
            "--registry", str(SHARED / "sources.json"), "--output-dir", str(CACHE),
            "--allow-restricted-403"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["inference", "training"])
    args = parser.parse_args()
    repo = WORKSPACE / f"{args.scope}_error_review"
    preflight(repo)
    check_registry(repo, args.scope)
    subprocess.run(collector_command(args.scope), check=True)


if __name__ == "__main__":
    main()
