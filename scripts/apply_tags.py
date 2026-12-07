"""把 tags.txt 里的 tag 应用到注册表。

tags.txt 是主人手动维护的 tag 清单（放在 documents 目录下）。
格式（每行一篇文档）：
    《伊尼舍林的报丧女妖》.md：影评，存在主义，麦克尤恩
    2604.10551v1.pdf：视频增强，综述

分隔符用的是【全角】的 "：" 和 "，"（主人手写的），
但为了容错，全角/半角都认。

⚠️ 只改【注册表】的 tags_json，不重新切分、不重新向量化 ——
   tag 是元数据，跟内容无关。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from retrieval.registry import DocRegistry  # noqa: E402

TAGS_FILE = "tags.txt"


def parse_tags_file(text: str) -> dict[str, list[str]]:
    """解析 tags.txt → {文件名: [tag, ...]}

    ⚠️ 分隔符用【最右】的那个 —— 文件名本身可能含全角冒号
       （例："长周期：人口、权力与技术.txt：资本主义，经济史"）。
       用最右的冒号才能把文件名和 tag 列表分开。
    """
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # 找最右边的分隔符（全角优先）
        sep = None
        for cand in ("：", ":"):
            idx = line.rfind(cand)
            if idx > 0:
                if sep is None or idx > sep[1]:
                    sep = (cand, idx)
        if sep is None:
            continue
        name = line[: sep[1]].strip()
        tags_part = line[sep[1] + 1:]
        tags = [t.strip() for t in tags_part.replace("，", ",").split(",") if t.strip()]
        if name:
            out[name] = tags
    return out


def main() -> int:
    tags_path = config.DOCUMENTS_DIR / TAGS_FILE
    if not tags_path.exists():
        print(f"找不到 {tags_path}")
        return 1

    registry = DocRegistry()
    docs = registry.list_all()

    # 文件名 → doc_id（按 basename 匹配）
    by_name = {Path(d["path"]).name: d for d in docs}
    # 有些主人写的是标题而非文件名，补一张表
    by_title = {d["title"]: d for d in docs}

    parsed = parse_tags_file(tags_path.read_text(encoding="utf-8"))
    print(f"tags.txt 解析出 {len(parsed)} 篇文档的 tag")

    applied = 0
    missed = []
    for name, tags in parsed.items():
        doc = by_name.get(name) or by_title.get(name)
        if not doc:
            # 退一步：去掉扩展名再试
            stem = Path(name).stem
            doc = next((d for d in docs if Path(d["path"]).stem == stem), None)
        if not doc:
            missed.append(name)
            continue

        # ⚠️ 保留已有 tag（frontmatter 里的），只是合并
        existing = json.loads(doc.get("tags_json") or "[]")
        merged = list(dict.fromkeys(list(existing) + tags))
        registry.update_tags(doc["doc_id"], merged)
        applied += 1
        print(f"  ✓ {doc['title'][:30]:<32} {merged}")

    if missed:
        print(f"\n⚠️ 有 {len(missed)} 行没匹配上文档：")
        for m in missed:
            print(f"    {m}")

    print(f"\n已应用 {applied} 篇")
    return 0


if __name__ == "__main__":
    sys.exit(main())
