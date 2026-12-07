"""从 ModelScope 下载模型到本地（纯标准库，不依赖 venv）。

国内实测：ModelScope ~8.4 MB/s，hf-mirror ~0.28 MB/s，快 30 倍。

用法：
    python scripts/download_models.py                 # 下载全部需要的模型
    python scripts/download_models.py Qwen/Qwen3-Embedding-0.6B
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

API = "https://www.modelscope.cn/api/v1/models/{model}/repo/files?Revision=master&Recursive=true"
DL = "https://www.modelscope.cn/models/{model}/resolve/master/{path}"

# 默认需要的模型
DEFAULT_MODELS = [
    "Qwen/Qwen3-Embedding-0.6B",
    "BAAI/bge-reranker-v2-m3",
]

# 跳过的路径前缀 / 后缀（重复权重、文档、图片）
SKIP_PREFIX = ("onnx/", "openvino/", "figures/", "_commit_savings/", "coreml/")
SKIP_SUFFIX = (".md", ".png", ".jpg", ".gitattributes", ".gitignore")

TARGET_ROOT = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))


def fetch_file_list(model: str) -> list[dict]:
    url = API.format(model=model)
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [f for f in data["Data"]["Files"] if f.get("Type") == "blob"]


def should_skip(path: str) -> bool:
    p = path.lower()
    return p.startswith(SKIP_PREFIX) or p.endswith(SKIP_SUFFIX)


def download(model: str, path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"    跳过（已存在）{path}")
        return
    url = DL.format(model=model, path=path)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    tmp.replace(dest)
    mb = total / 1024 / 1024
    print(f"    ✓ {path}  ({mb:.1f} MB)")


def main() -> int:
    models = sys.argv[1:] or DEFAULT_MODELS
    TARGET_ROOT.mkdir(parents=True, exist_ok=True)

    for model in models:
        print(f"\n=== {model} ===")
        local_dir = TARGET_ROOT / model.replace("/", "__")
        try:
            files = fetch_file_list(model)
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] 取文件列表失败: {exc}")
            return 1

        wanted = [f for f in files if not should_skip(f["Path"])]
        total_mb = sum(f.get("Size", 0) for f in wanted) / 1024 / 1024
        print(f"  待下载 {len(wanted)} 个文件，合计 {total_mb:.1f} MB -> {local_dir}")

        for f in wanted:
            try:
                download(model, f["Path"], local_dir / f["Path"])
            except Exception as exc:  # noqa: BLE001
                print(f"    [WARN] {f['Path']} 下载失败: {exc}")

        print(f"  完成 -> {local_dir}")

    print("\n模型根目录：", TARGET_ROOT)
    print("用法：把上面的本地路径传给 HuggingFaceEmbeddings(model_name=...) / CrossEncoder(...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
