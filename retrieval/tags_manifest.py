"""tags.md —— 批量打 tag 的清单。

【为什么要有】
    tag 是语义建边的唯一入口，但入库时能自动拿到 tag 的只有 md 的 frontmatter
    （21 篇 txt + 10 篇 pdf 完全没这条路）。逐篇 /tag 又太慢。
    → add_folder 入库时生成一份清单，用户填完，apply_tags 一次打完。

【格式】
    # tags

    - 戈达尔.txt：
    - 场域与语言.txt：社会学，语言学
    - 2604.10551v1.pdf：

    · 只认【列表项】（- 或 * 开头），其余行忽略但会【报告出来】
    · 分隔符用【最右】的全角/半角冒号 —— 文件名本身可能含冒号
    · tag 之间用全角/半角逗号
    · tag 留空 = 跳过这篇（【不覆盖】已有 tag）

【语义】
    apply_tags 是【替换】不是合并：清单里写了什么，这篇就是什么。
    所以生成清单时会把文档【当前的 tag 预填进去】（含 frontmatter 的），
    用户自己决定要不要改 —— 不会因为留空而丢 tag。

【边界】只管 documents/ 根目录下的文件（扁平结构）；qa/ 里的 QA 文档
        不进清单也不许被打 tag（QA 是"指针"，不是"内容"）。
"""

from __future__ import annotations

from pathlib import Path

import config

MANIFEST_NAME = "tags.md"
"""清单文件名。⚠️ 必须在 retrieval.ingest.RESERVED_NAMES 里，否则会被当文档入库。"""


def manifest_path(documents_dir: Path | None = None) -> Path:
    return Path(documents_dir or config.DOCUMENTS_DIR) / MANIFEST_NAME


def parse_manifest(text: str) -> tuple[dict[str, list[str]], list[str]]:
    """解析清单 → ({文件名: [tag, ...]}, 没能解析的行)。

    ⚠️ 保留【出现顺序】—— 用户可能自己排过序，写回时不要打乱。
    """
    entries: dict[str, list[str]] = {}
    unparsed: list[str] = []

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(("-", "*")):
            unparsed.append(line)
            continue

        body = line.lstrip("-*").strip()
        sep = None
        for cand in ("：", ":"):
            idx = body.rfind(cand)
            if idx > 0 and (sep is None or idx > sep[1]):
                sep = (cand, idx)

        if sep is None:
            name, tags_part = body, ""  # 没写冒号 → 当成"文件名，tag 空"
        else:
            name = body[: sep[1]].strip()
            tags_part = body[sep[1] + 1 :]

        tags = [
            t.strip()
            for t in tags_part.replace("，", ",").split(",")
            if t.strip()
        ]
        if name:
            entries[name] = tags

    return entries, unparsed


def render_manifest(entries: dict[str, list[str]]) -> str:
    """渲染回 markdown。"""
    lines = ["# tags", ""]
    for name, tags in entries.items():
        lines.append(f"- {name}：{'，'.join(tags)}" if tags else f"- {name}：")
    return "\n".join(lines) + "\n"


def _flat_docs(registry) -> list[dict]:
    """documents/ 根目录下的文档（扁平）—— 排除 qa/ 等子目录。"""
    return [d for d in registry.list_all() if "/" not in (d.get("path") or "")]


def sync_manifest(documents_dir: Path | None = None, registry=None) -> dict:
    """生成/补全清单。

    · 已有的条目【原样保留】（用户填的 tag 不能被覆盖）
    · 库里还没列的文档补一条，tag 预填它当前的值（frontmatter / 之前打的）

    返回 {"path", "entries", "added": [文件名...]}
    """
    from retrieval.registry import DocRegistry

    registry = registry or DocRegistry()
    docs_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    path = manifest_path(docs_dir)

    existing: dict[str, list[str]] = {}
    if path.exists():
        existing, _ = parse_manifest(path.read_text(encoding="utf-8"))

    added: list[str] = []
    for d in sorted(_flat_docs(registry), key=lambda x: x["path"]):
        name = Path(d["path"]).name
        if name not in existing:
            existing[name] = list(d.get("tags") or [])
            added.append(name)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_manifest(existing), encoding="utf-8")
    return {"path": str(path), "entries": len(existing), "added": added}


def apply_manifest(
    documents_dir: Path | None = None,
    registry=None,
    graph=None,
    store=None,
) -> dict:
    """按清单打 tag（替换）+ 清掉这些文档的旧语义边 + 重建边。

    返回：
      updated    真的改了 tag 的文档
      unchanged  清单里的 tag 和已有的一样
      blank      tag 留空的（跳过，不覆盖）
      unresolved 清单里有、库里找不到的
      ambiguous  同名多篇（扁平结构下理论上不会发生，防御）
      unparsed   清单里没能解析的行
      edges      建边统计
    """
    from retrieval.doc_graph import get_graph
    from retrieval.ingest import _update_graph
    from retrieval.registry import DocRegistry

    registry = registry or DocRegistry()
    graph = graph or get_graph()
    docs_dir = Path(documents_dir or config.DOCUMENTS_DIR)
    path = manifest_path(docs_dir)
    if not path.exists():
        raise FileNotFoundError(f"清单不存在：{path}（先跑 add_folder 生成）")

    entries, unparsed = parse_manifest(path.read_text(encoding="utf-8"))

    by_name: dict[str, list[dict]] = {}
    for d in _flat_docs(registry):
        by_name.setdefault(Path(d["path"]).name, []).append(d)

    updated: list[dict] = []
    unchanged: list[str] = []
    blank: list[str] = []
    unresolved: list[str] = []
    ambiguous: list[str] = []
    changed_ids: list[str] = []

    for name, tags in entries.items():
        if not tags:
            blank.append(name)
            continue
        hits = by_name.get(name) or []
        if not hits:
            unresolved.append(name)
            continue
        if len(hits) > 1:
            ambiguous.append(name)
            continue

        d = hits[0]
        before = list(d.get("tags") or [])
        if before == tags:
            unchanged.append(name)
            continue

        registry.update_tags(d["doc_id"], tags)
        changed_ids.append(d["doc_id"])
        updated.append(
            {
                "doc_id": d["doc_id"],
                "name": name,
                "tags_before": before,
                "tags": tags,
            }
        )

    edges: dict = {}
    if changed_ids:
        # ⚠️ 改过 tag → 这几篇的旧语义边作废（可能来自被删掉的 tag），先清再重建。
        #    和 GUI 的 /tag 同一套做法（commands.py）。
        for did in changed_ids:
            graph.remove_doc_kind(did, "sem")
        edges = _update_graph(
            registry, changed_ids, documents_dir=docs_dir, store=store, verbose=False
        )

    return {
        "manifest": str(path),
        "updated": updated,
        "unchanged": unchanged,
        "blank": blank,
        "unresolved": unresolved,
        "ambiguous": ambiguous,
        "unparsed": unparsed,
        "edges": {
            "link": edges.get("link", 0),
            "sem": edges.get("sem", 0),
            "mode": edges.get("mode"),
        },
    }
