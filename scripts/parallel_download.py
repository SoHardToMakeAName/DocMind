"""并行分块下载器 —— 用于慢速镜像上的大文件（PyTorch CUDA wheel 等）。

单连接被镜像限速到 ~290 KB/s，多线程 Range 并行可显著提速。

用法：
    python scripts/parallel_download.py <url> <output> [--conns 16] [--chunk 8M]

示例：
    python scripts/parallel_download.py \\
      "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl" \\
      torch_cu128.whl --conns 16
"""
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def parse_size(text: str) -> int:
    m = re.match(r"(\d+)", text.strip())
    return int(m.group(1)) if m else 0


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def download(url: str, out: Path, conns: int = 16, chunk_mb: int = 8) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = parse_size(resp.headers.get("Content-Length", "0"))
        accept_ranges = resp.headers.get("Accept-Ranges", "none")
    print(f"文件大小 {human(total)}  Accept-Ranges={accept_ranges}")

    if total == 0:
        print("[FAIL] 拿不到 Content-Length")
        return 1

    chunk = chunk_mb * 1024 * 1024
    parts = [(s, min(s + chunk, total) - 1) for s in range(0, total, chunk)]
    print(f"切成 {len(parts)} 块，每块 {chunk_mb}MB，并发 {conns}")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with open(tmp, "wb") as fh:
        fh.truncate(total)

    done = [0] * len(parts)
    lock = threading.Lock()
    idx = [0]
    start_time = [time.time()]

    def worker():
        while True:
            with lock:
                if idx[0] >= len(parts):
                    return
                i = idx[0]
                idx[0] += 1
            s, e = parts[i]
            for attempt in range(4):
                try:
                    r = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}"})
                    with urllib.request.urlopen(r, timeout=120) as resp:
                        data = resp.read()
                    if len(data) != (e - s + 1):
                        raise IOError(f"长度不符 {len(data)} != {e - s + 1}")
                    with open(tmp, "r+b") as fh:
                        fh.seek(s)
                        fh.write(data)
                    with lock:
                        done[i] = 1
                        got = sum(done) * chunk_mb
                        el = time.time() - start_time[0]
                        rate = got / max(el, 0.001)
                        print(
                            f"  [{sum(done)}/{len(parts)}] {human(got)} "
                            f"平均 {human(rate)}/s 已用 {el:.0f}s",
                            flush=True,
                        )
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == 3:
                        print(f"  [FAIL] 分块 {i} ({s}-{e}): {exc}", flush=True)
                        return
                    time.sleep(2 * (attempt + 1))

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(conns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if sum(done) != len(parts):
        print(f"[FAIL] 只完成 {sum(done)}/{len(parts)} 块")
        return 1

    tmp.replace(out)
    el = time.time() - start_time[0]
    print(f"[PASS] 完成 {human(total)} 用时 {el:.0f}s 平均 {human(total / max(el, 0.001))}/s")
    print(f"       -> {out}")
    return 0


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    url, out = sys.argv[1], Path(sys.argv[2])
    conns = 16
    chunk_mb = 8
    if "--conns" in sys.argv:
        conns = int(sys.argv[sys.argv.index("--conns") + 1])
    if "--chunk" in sys.argv:
        chunk_mb = int(sys.argv[sys.argv.index("--chunk") + 1])
    return download(url, out, conns, chunk_mb)


if __name__ == "__main__":
    sys.exit(main())
