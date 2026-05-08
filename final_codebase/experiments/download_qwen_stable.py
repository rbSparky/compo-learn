#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-4B")
HF_HOME = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
LOG = Path(os.environ.get("DOWNLOAD_LOG", "outputs/qwen_download_stable/download.log"))
LOG.parent.mkdir(parents=True, exist_ok=True)


def model_bytes() -> int:
    root = HF_HOME / "hub" / "models--Qwen--Qwen3.5-4B"
    if not root.exists():
        return 0
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except FileNotFoundError:
                pass
    return total


def log(msg: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with LOG.open("a") as f:
        f.write(f"{stamp} {msg}\n")
    print(f"{stamp} {msg}", flush=True)


def main() -> None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    start = time.time()
    last_t = start
    last_b = model_bytes()
    log(f"start model={MODEL_ID} bytes={last_b}")
    # Run the real download in a child process so the monitor can keep logging
    # stable byte deltas without relying on tqdm output.
    code = (
        "from huggingface_hub import snapshot_download; "
        f"print(snapshot_download({MODEL_ID!r}, max_workers=1, resume_download=True))"
    )
    proc = subprocess.Popen(["python", "-c", code])
    while proc.poll() is None:
        time.sleep(30)
        now = time.time()
        b = model_bytes()
        speed = (b - last_b) / max(now - last_t, 1) / (1024 * 1024)
        log(f"bytes={b} delta_mb={(b-last_b)/(1024*1024):.1f} speed_mbps={speed:.2f}")
        last_t = now
        last_b = b
    rc = proc.wait()
    b = model_bytes()
    elapsed = time.time() - start
    log(f"done rc={rc} bytes={b} elapsed_sec={elapsed:.1f} avg_mbps={b/max(elapsed,1)/(1024*1024):.2f}")
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
