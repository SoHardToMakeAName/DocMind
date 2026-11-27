"""父子块切分器。

**参考实现**：`agentic-rag-for-dummies-main/project/document_chunker.py`（191 行）
本文件是它的移植 + 3 处改动，改动理由都写在对应位置。

参考实现的 5 步：
  1. 按 H1/H2/H3 切           → 本文件由 parser.py 做（见 parser.Section）
  2. 累积合并小的（≥ MIN）    → __merge_small_parents
  3. 切掉超大的（> MAX）      → __split_large_parents
  4. 清理小的 + 均衡二分      → __clean_small_chunks / __rebalance_pair
  5. 生成子块（500/100）      → __create_child_chunks

三处改动：
  ① 自适应块大小：按文档总字符数选 MIN/MAX（参考实现是写死的 2000/4000）
  ② 合并时不拼接路径：父块记 section_paths **列表**（参考实现拼成 "A -> B -> C"）
  ③ 表格保护：表格整体进一个子块，不被拦腰斩断（参考实现完全没有表格处理）
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from retrieval.parser import ParsedDoc, Section


@dataclass
class ParentChunk:
    """父块（落盘 + 引用溯源的单位）。"""

    parent_id: str
    doc_id: str
    source: str
    text: str
    section_paths: list[str]
    page_no: int | None
    has_table: bool
    char_len: int


@dataclass
class ChildChunk:
    """子块（进向量库的单位）。"""

    child_id: str
    parent_id: str
    doc_id: str
    source: str
    text: str
    index: int
    section_paths: list[str]
    is_table: bool
    parent_size: int = 1
    """父块共有几个子块。

    ⚠️ 这是给 LLM 的判断依据：检索命中子块时，LLM 看到「父块共 5 段，
    这是第 3 段」就能推断自己拿到的是**片段**，从而决定要不要拉父块全文。
    没有这个字段，LLM 只能盲判。
    """


# ═══════════════════════════════════════════════════════════
# 表格识别
# ═══════════════════════════════════════════════════════════
def _is_table_row(line: str) -> bool:
    """一行是不是 markdown 表格行。"""
    s = line.strip()
    return len(s) > 1 and s.startswith("|") and s.endswith("|")


def segment_by_tables(text: str) -> list[tuple[str, str]]:
    """把文本切成 [("text"|"table", 内容)] 的序列。

    规则（DAY2_SPEC §6.2）：
      · 连续 ≥2 行表格行才算表格（单行含 `|` 不算）
      · 表格前后有空行不中断表格块
      · 代码块（``` 围栏）里的 `|` 不算表格
    """
    lines = text.splitlines(keepends=True)
    segments: list[tuple[str, str]] = []
    buf: list[str] = []
    in_code = False
    i = 0

    while i < len(lines):
        line = lines[i]

        if line.strip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            i += 1
            continue

        if not in_code and _is_table_row(line):
            j = i
            while j < len(lines) and _is_table_row(lines[j]):
                j += 1
            if j - i >= 2:  # ≥2 行才算表格
                if buf:
                    segments.append(("text", "".join(buf)))
                    buf = []
                segments.append(("table", "".join(lines[i:j])))
                i = j
                continue

        buf.append(line)
        i += 1

    if buf:
        segments.append(("text", "".join(buf)))
    return segments


def trim_table(table_text: str, budget: int) -> str:
    """超大表格：只留表头 + 分隔行 + 前 N 行数据（填满 budget 为止）。

    丢弃的不是数据 —— 父块里存的是完整表格，LLM 从父块能看到全部。
    """
    lines = table_text.rstrip("\n").split("\n")
    if len(lines) <= 2:
        return table_text

    header = lines[:2]
    rest = lines[2:]
    kept: list[str] = []
    size = sum(len(x) + 1 for x in header)

    for line in rest:
        if size + len(line) + 1 > budget:
            break
        kept.append(line)
        size += len(line) + 1

    out = "\n".join(header + kept)
    if len(kept) < len(rest):
        out += "\n[表格已截断]"
    return out


# ═══════════════════════════════════════════════════════════
# 切分器
# ═══════════════════════════════════════════════════════════
class DocumentChunker:
    """父子块切分器。

    阈值来自 config；分档由 `pick_band` 按文档总字符数决定。
    """

    def __init__(
        self,
        min_parent_size: int | None = None,
        max_parent_size: int | None = None,
        child_chunk_size: int | None = None,
        child_chunk_overlap: int | None = None,
    ):
        self.min_parent_size = min_parent_size or config.MIN_PARENT_SIZE
        self.max_parent_size = max_parent_size or config.MAX_PARENT_SIZE
        self.child_chunk_size = child_chunk_size or config.CHILD_CHUNK_SIZE
        self.child_chunk_overlap = child_chunk_overlap or config.CHILD_CHUNK_OVERLAP

        if self.min_parent_size <= 0 or self.max_parent_size < self.min_parent_size:
            raise ValueError("父块大小参数非法")
        if not 0 <= self.child_chunk_overlap < self.child_chunk_size:
            raise ValueError("子块 overlap 必须小于 size")
        # 硬约束：父块必须明显大于子块，否则 small-to-big 只剩一半
        if self.min_parent_size < 2 * self.child_chunk_size:
            raise ValueError(
                f"MIN_PARENT_SIZE({self.min_parent_size}) 必须 ≥ 2×CHILD_CHUNK_SIZE"
                f"({2 * self.child_chunk_size})，否则 small-to-big 失效"
            )

        self.__child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_chunk_size, chunk_overlap=self.child_chunk_overlap
        )

    # ── 改动 ①：自适应分档 ──────────────────────────────────
    def pick_band(self, doc_char_len: int) -> tuple[int, int]:
        """按文档总字符数选 (MIN, MAX)。"""
        for limit, min_size, max_size in config.PARENT_SIZE_BANDS:
            if doc_char_len < limit:
                return min_size, max_size
        return config.PARENT_SIZE_BANDS[-1][1], config.PARENT_SIZE_BANDS[-1][2]

    # ── 主流程 ──────────────────────────────────────────────
    def create_chunks(
        self, parsed: ParsedDoc, doc_id: str
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        """一份文档 → (父块列表, 子块列表)。"""
        min_size, max_size = self.pick_band(parsed.char_len)

        # 用本次选中的档位跑一遍流水线
        sections = [
            Document(
                page_content=section.text,
                metadata={
                    "source": parsed.path.name,
                    "doc_id": doc_id,
                    "section_paths": [section.path],
                    "page_no": section.page_no,
                },
            )
            for section in parsed.sections
        ]
        if not sections:
            return [], []

        merged = self.__merge_small_parents(sections, min_size)
        split = self.__split_large_parents(merged, max_size)
        cleaned = self.__clean_small_chunks(split, min_size, max_size)

        return self.__create_child_chunks(cleaned, doc_id, parsed.path.name)

    # ── 步骤 2：合并小 section（照抄参考实现 :76-100）──────
    def __merge_small_parents(self, chunks: list[Document], min_size: int) -> list[Document]:
        if not chunks:
            return []

        merged: list[Document] = []
        current: Document | None = None

        for chunk in chunks:
            if current is None:
                current = chunk
            else:
                current.page_content += "\n\n" + chunk.page_content
                self.__merge_metadata(current.metadata, chunk.metadata)

            if len(current.page_content) >= min_size:
                merged.append(current)
                current = None

        if current is not None:
            if merged:
                merged[-1].page_content += "\n\n" + current.page_content
                self.__merge_metadata(merged[-1].metadata, current.metadata)
            else:
                merged.append(current)

        return merged

    # ── 步骤 3：切超大父块（照抄参考实现 :102-116）────────
    def __split_large_parents(self, chunks: list[Document], max_size: int) -> list[Document]:
        out: list[Document] = []
        for chunk in chunks:
            if len(chunk.page_content) <= max_size:
                out.append(chunk)
            else:
                # 优先在段落边界（\n\n）切；实在切不动才退到词/字符
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=max_size,
                    chunk_overlap=self.child_chunk_overlap,
                    separators=["\n\n", "\n", " ", ""],
                )
                out.extend(splitter.split_documents([chunk]))
        return out

    # ── 步骤 4：清理小块 + 均衡二分（照抄参考实现 :118-182）──
    def __clean_small_chunks(
        self, chunks: list[Document], min_size: int, max_size: int
    ) -> list[Document]:
        cleaned: list[Document] = []

        for i, chunk in enumerate(chunks):
            if len(chunk.page_content) < min_size:
                if (
                    cleaned
                    and len(cleaned[-1].page_content) + 2 + len(chunk.page_content) <= max_size
                ):
                    cleaned[-1].page_content += "\n\n" + chunk.page_content
                    self.__merge_metadata(cleaned[-1].metadata, chunk.metadata)
                elif (
                    i < len(chunks) - 1
                    and len(chunk.page_content) + 2 + len(chunks[i + 1].page_content) <= max_size
                ):
                    chunks[i + 1].page_content = (
                        chunk.page_content + "\n\n" + chunks[i + 1].page_content
                    )
                    self.__merge_metadata(chunks[i + 1].metadata, chunk.metadata)
                else:
                    cleaned.append(chunk)
            else:
                cleaned.append(chunk)

        for i, chunk in enumerate(cleaned):
            if len(chunk.page_content) >= min_size or len(cleaned) == 1:
                continue
            if i < len(cleaned) - 1:
                cleaned[i], cleaned[i + 1] = self.__rebalance_pair(
                    chunk, cleaned[i + 1], min_size, max_size
                )
            else:
                cleaned[i - 1], cleaned[i] = self.__rebalance_pair(
                    cleaned[i - 1], chunk, min_size, max_size
                )

        return cleaned

    def __rebalance_pair(
        self, first: Document, second: Document, min_size: int, max_size: int
    ) -> tuple[Document, Document]:
        """把两个小块二分均衡（照抄参考实现 :118-153）。"""
        combined = first.page_content.rstrip() + "\n\n" + second.page_content.lstrip()
        lower = max(1, len(combined) - max_size)
        upper = min(max_size, len(combined) - 1)
        if len(combined) >= 2 * min_size:
            lower = max(lower, min_size)
            upper = min(upper, len(combined) - min_size)
        preferred = min(max(len(combined) // 2, lower), upper)

        split_at = preferred
        for separator in ("\n\n", "\n", " "):
            before = combined.rfind(separator, lower, preferred + 1)
            after = combined.find(separator, preferred, upper + 1)
            if before >= lower:
                split_at = before
                break
            if after != -1:
                split_at = after
                break

        left_text = combined[:split_at].rstrip()
        right_text = combined[split_at:].lstrip()
        if len(combined) >= 2 * min_size and (
            len(left_text) < min_size or len(right_text) < min_size
        ):
            split_at = preferred
            left_text, right_text = combined[:split_at], combined[split_at:]
        if not left_text or not right_text:
            return first, second

        metadata = dict(first.metadata)
        self.__merge_metadata(metadata, second.metadata)
        first.page_content, first.metadata = left_text, dict(metadata)
        second.page_content, second.metadata = right_text, dict(metadata)
        return first, second

    # ── 步骤 5：生成子块（改动 ②③）────────────────────────
    def __create_child_chunks(
        self, parents: list[Document], doc_id: str, source_name: str
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        all_parents: list[ParentChunk] = []
        all_children: list[ChildChunk] = []

        for i, parent in enumerate(parents):
            parent_id = f"{doc_id}_p{i}"
            segments = segment_by_tables(parent.page_content)
            has_table = any(kind == "table" for kind, _ in segments)

            parent.metadata.update(
                {
                    "source": source_name,
                    "doc_id": doc_id,
                    "parent_id": parent_id,
                    "has_table": has_table,
                }
            )

            all_parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    source=source_name,
                    text=parent.page_content,
                    section_paths=list(parent.metadata.get("section_paths", [])),
                    page_no=parent.metadata.get("page_no"),
                    has_table=has_table,
                    char_len=len(parent.page_content),
                )
            )

            # 改动 ③：表格整体成子块，不被拦腰斩断
            index = 0
            parent_children: list[ChildChunk] = []
            for kind, segment in segments:
                if kind == "table":
                    text = trim_table(segment, self.child_chunk_size)
                    parent_children.append(
                        ChildChunk(
                            child_id=f"{parent_id}_c{index}",
                            parent_id=parent_id,
                            doc_id=doc_id,
                            source=source_name,
                            text=text,
                            index=index,
                            section_paths=list(parent.metadata.get("section_paths", [])),
                            is_table=True,
                        )
                    )
                    index += 1
                else:
                    if not segment.strip():
                        continue
                    for piece in self.__child_splitter.split_text(segment):
                        if not piece.strip():
                            continue
                        parent_children.append(
                            ChildChunk(
                                child_id=f"{parent_id}_c{index}",
                                parent_id=parent_id,
                                doc_id=doc_id,
                                source=source_name,
                                text=piece,
                                index=index,
                                section_paths=list(parent.metadata.get("section_paths", [])),
                                is_table=False,
                            )
                        )
                        index += 1

            # 每个子块都记下"父块共有几个子块" → LLM 判断自己拿到的是不是片段
            for child in parent_children:
                child.parent_size = len(parent_children)
            all_children.extend(parent_children)

        return all_parents, all_children

    # ── metadata 合并（改动 ②）─────────────────────────────
    @staticmethod
    def __merge_metadata(target: dict, source: dict) -> None:
        """合并 metadata。

        改动 ②：`section_paths` 是**列表**，合并时**拼接**（而不是像参考实现那样
        把标题路径拼成 "A -> B -> C" 字符串）。
        """
        for key, value in source.items():
            if key == "section_paths":
                existing = list(target.get(key, []))
                for item in value or []:
                    if item not in existing:
                        existing.append(item)
                target[key] = existing
            elif key not in target:
                target[key] = value
