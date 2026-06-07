"""
文档切块模块 (smart chunking)
================================

设计目标：避免"死板切块"，利用 markdown 文档的天然结构，实现 small2big 父子块。

切块分三步：
  1. 粗切：按 markdown 标题层级(#/##/###)切成"父块"(big)，带 heading_path。
     - 超小节(<MIN_PARENT_CHARS)向上合并，避免碎片化
     - 超大父块(>MAX_PARENT_CHARS)按段落边界续切
  2. 特殊保护：markdown 表格、代码块整块识别，绝不切断
  3. 细切：父块过大时，内部用"语义分块(embedding 算相邻相似度)"切成"子块"(small)
     - 子块用于建向量做检索；命中后 small2big 返回所属父块
     - LLM 命题分块：框架保留但本期禁用(见 _llm_proposition_split)

依赖：一个 embed_batch(texts)->List[List[float]] 的 embedding 函数。
      本文件用 EmbeddingFn 协议解耦，真实环境传入 BGE-M3 客户端的 embed_batch。
"""

from __future__ import annotations

import re
import math
import uuid
from dataclasses import dataclass, field
from typing import List, Callable, Optional, Tuple

# ----------------------------- 可配置参数 -----------------------------
# 这些都是经验默认值，部署后可按真实文档压测调整
MAX_PARENT_CHARS = 1500      # 父块字符上限，超过则在父块内做子块细切/续切
MIN_PARENT_CHARS = 200       # 父块字符下限，小于此值的相邻小节尝试合并
MAX_SUBCHUNK_CHARS = 500     # 子块字符上限(语义分块时单块不超过此长度)
MIN_SUBCHUNK_CHARS = 80      # 子块字符下限(过短的语义片段向后合并)
SEMANTIC_THRESHOLD = 0.82    # 语义相似度阈值：相邻片段相似度低于此值视为话题边界
                             # 注意：BGE-M3 归一化后用余弦相似度，值域约[0,1]，越大越像

# embedding 函数协议：输入文本列表，返回等长的向量列表
EmbeddingFn = Callable[[List[str]], List[List[float]]]


# ----------------------------- 数据结构 -----------------------------
@dataclass
class Chunk:
    """统一的块结构，父块和子块都用它。"""
    text: str                              # 块的正文
    level: str                             # "parent" 或 "child"
    heading_path: str = ""                 # 标题路径，如 "实施例 > 实施例3"
    parent_id: Optional[str] = None        # 子块指向所属父块的 id (small2big 关键)
    chunk_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    chunk_index: int = 0                   # 在文档中的顺序，用于溯源
    is_table: bool = False                 # 是否为表格块(整块保护)
    is_code: bool = False                  # 是否为代码块(整块保护)

    def __repr__(self) -> str:
        tag = "TABLE" if self.is_table else ("CODE" if self.is_code else self.level.upper())
        preview = self.text.replace("\n", " ")[:50]
        return f"<{tag} idx={self.chunk_index} path='{self.heading_path}' '{preview}...'>"


# ----------------------------- 第二步：特殊结构识别 -----------------------------
def _split_protected_blocks(text: str) -> List[Tuple[str, str]]:
    """
    把文本切成 (类型, 内容) 片段序列，识别出需要整块保护的表格和代码块。
    类型为 "table" / "code" / "text"。
    保护块在后续切分中绝不会被拆开。
    """
    segments: List[Tuple[str, str]] = []
    lines = text.split("\n")
    i = 0
    n = len(lines)

    def is_table_line(s: str) -> bool:
        # markdown 表格行：以 | 开头结尾，或含多个 |
        s = s.strip()
        return s.startswith("|") and s.count("|") >= 2

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # --- 代码块：``` 围起来的整段 ---
        if stripped.startswith("```"):
            buf = [line]
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            if i < n:  # 收尾的 ```
                buf.append(lines[i])
                i += 1
            segments.append(("code", "\n".join(buf)))
            continue

        # --- 表格：连续的表格行 ---
        if is_table_line(line):
            buf = [line]
            i += 1
            while i < n and (is_table_line(lines[i]) or lines[i].strip() == ""):
                # 允许表格中间的空行，但遇到非表格内容就停
                if lines[i].strip() == "" and (i + 1 >= n or not is_table_line(lines[i + 1])):
                    break
                buf.append(lines[i])
                i += 1
            segments.append(("table", "\n".join(buf)))
            continue

        # --- 普通文本：累积到下一个保护块前 ---
        buf = [line]
        i += 1
        while i < n:
            nxt = lines[i]
            if nxt.strip().startswith("```") or is_table_line(nxt):
                break
            buf.append(nxt)
            i += 1
        seg_text = "\n".join(buf)
        if seg_text.strip():
            segments.append(("text", seg_text))

    return segments


# ----------------------------- 第一步：按标题层级粗切父块 -----------------------------
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class _Section:
    """中间结构：一个标题节及其正文。"""
    level: int                # 标题级别 1-6；0 表示文档开头无标题的内容
    title: str
    heading_path: str
    body: str = ""


def _parse_sections(md_text: str) -> List[_Section]:
    """把 markdown 按标题切成若干 section，并维护 heading_path(标题路径)。"""
    lines = md_text.split("\n")
    sections: List[_Section] = []
    path_stack: List[Tuple[int, str]] = []   # [(level, title), ...] 维护当前标题层级栈

    current = _Section(level=0, title="", heading_path="")
    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            # 遇到新标题：先收尾上一个 section
            if current.body.strip() or current.title:
                sections.append(current)
            level = len(m.group(1))
            title = m.group(2).strip()
            # 更新标题栈：弹出 >= 当前级别的，再压入自己
            while path_stack and path_stack[-1][0] >= level:
                path_stack.pop()
            path_stack.append((level, title))
            heading_path = " > ".join(t for _, t in path_stack)
            current = _Section(level=level, title=title, heading_path=heading_path)
        else:
            current.body += line + "\n"
    if current.body.strip() or current.title:
        sections.append(current)
    return sections


# 合并策略：按标题独立为主线，只合并"明显过小"的碎片节。
# 阈值远低于 MIN_PARENT_CHARS——只收拾真正零碎的节(如孤立的一行小标题),
# 不动有实质内容的并列章节，保证 ## 级章节边界清晰、检索定位精准。
TINY_SECTION_CHARS = 80


def _section_len(sec: _Section) -> int:
    return len(sec.body.strip()) + len(sec.title)


def _merge_tiny_sections(sections: List[_Section]) -> List[_Section]:
    """
    超小节合并(保守版)：按标题独立为主线。
    只有当一个 section 的内容"明显过小"(< TINY_SECTION_CHARS)时，
    才把它并入前一个块；否则一律保持标题边界独立成块。

    这样：
      - 有实质内容的并列章节(技术领域 / 背景技术 / 实施例…)各自独立 → 检索定位准
      - 只有孤立小标题、零碎一两句这类碎片才被收拾，避免碎块污染检索
    """
    if not sections:
        return sections
    merged: List[_Section] = []
    for sec in sections:
        if merged and _section_len(sec) < TINY_SECTION_CHARS:
            prev = merged[-1]
            add = (("\n" + ("#" * sec.level) + " " + sec.title) if sec.title else "") + "\n" + sec.body
            prev.body += add
        else:
            merged.append(_Section(sec.level, sec.title, sec.heading_path, sec.body))
    return merged


# ----------------------------- 第三步：语义分块(子块细切) -----------------------------
def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _split_sentences(text: str) -> List[str]:
    """按中英文句末标点粗分句子，作为语义分块的最小单位。"""
    # 在句末标点后插入切分记号(保留标点)
    parts = re.split(r"(?<=[。！？!?\n])", text)
    return [p.strip() for p in parts if p and p.strip()]


def _semantic_split(text: str, embed_fn: EmbeddingFn) -> List[str]:
    """
    语义分块：把一段长文本按"相邻句子语义相似度"切成若干子块。
    相似度骤降处=话题边界。不调用 LLM，只用 embedding。
    """
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [text.strip()] if text.strip() else []

    # 给每个句子算向量
    vectors = embed_fn(sentences)

    # 相邻句子相似度，低于阈值则在此切开
    chunks: List[str] = []
    buf = [sentences[0]]
    buf_len = len(sentences[0])
    for i in range(1, len(sentences)):
        sim = _cosine(vectors[i - 1], vectors[i])
        # 边界条件：语义断裂 或 累积超长 → 切
        if (sim < SEMANTIC_THRESHOLD and buf_len >= MIN_SUBCHUNK_CHARS) or \
           (buf_len + len(sentences[i]) > MAX_SUBCHUNK_CHARS):
            chunks.append(" ".join(buf).strip())
            buf = [sentences[i]]
            buf_len = len(sentences[i])
        else:
            buf.append(sentences[i])
            buf_len += len(sentences[i])
    if buf:
        chunks.append(" ".join(buf).strip())
    return [c for c in chunks if c]


# --- LLM 命题分块：框架保留，本期禁用 -----------------------------------
# def _llm_proposition_split(text: str, llm_fn) -> List[str]:
#     """
#     【本期禁用】用 LLM 把文本拆成独立命题(proposition)。
#     质量最高但慢、占用 LLM 算力、有失真风险，且不可复现。
#     待语义分块上线后，如发现某些文档切得不够好，再开此开关做对比。
#     prompt 思路：要求 LLM 输出 JSON 列表，每个元素是一个自包含的事实陈述，
#                  不得改写原文数字/术语，只做切分。
#     """
#     raise NotImplementedError("LLM 命题分块本期不启用")


# ----------------------------- 主入口 -----------------------------
def chunk_markdown(md_text: str, embed_fn: Optional[EmbeddingFn] = None) -> List[Chunk]:
    """
    主切块函数。输入 markdown 文本，输出 Chunk 列表(父块 + 子块混合，靠 level/parent_id 区分)。

    流程：
      解析标题 → 合并超小节 → 对每个 section：
        识别表格/代码(整块保护) → 文本部分按长度决定是否语义细切
        → 生成父块 + (必要时)子块

    参数:
      md_text  : markdown 文本
      embed_fn : embedding 批量函数；为 None 时不做语义子块细切(只出父块)，便于无模型环境测试结构
    返回:
      List[Chunk]
    """
    sections = _parse_sections(md_text)
    sections = _merge_tiny_sections(sections)

    all_chunks: List[Chunk] = []
    idx = 0

    for sec in sections:
        body = sec.body.strip()
        if not body:
            continue
        heading_path = sec.heading_path or "(无标题)"

        # 父块正文 = 标题 + 正文(标题带上有助于上下文完整)
        parent_text = ((("#" * sec.level + " " + sec.title + "\n") if sec.title else "") + body).strip()

        parent = Chunk(
            text=parent_text,
            level="parent",
            heading_path=heading_path,
            chunk_index=idx,
        )
        idx += 1
        all_chunks.append(parent)

        # --- 决定要不要切子块 ---
        # 父块在长度上限内：父块自己也作为一个子块(检索单位)，不再细切
        if len(parent_text) <= MAX_PARENT_CHARS:
            child = Chunk(
                text=parent_text,
                level="child",
                heading_path=heading_path,
                parent_id=parent.chunk_id,
                chunk_index=idx,
            )
            idx += 1
            all_chunks.append(child)
            continue

        # 父块超长：按特殊结构拆，文本部分语义细切，表格/代码整块成子块
        segments = _split_protected_blocks(body)
        for seg_type, seg_text in segments:
            seg_text = seg_text.strip()
            if not seg_text:
                continue

            if seg_type == "table":
                all_chunks.append(Chunk(
                    text=seg_text, level="child", heading_path=heading_path,
                    parent_id=parent.chunk_id, chunk_index=idx, is_table=True,
                ))
                idx += 1
            elif seg_type == "code":
                all_chunks.append(Chunk(
                    text=seg_text, level="child", heading_path=heading_path,
                    parent_id=parent.chunk_id, chunk_index=idx, is_code=True,
                ))
                idx += 1
            else:  # 普通文本
                if embed_fn is not None and len(seg_text) > MAX_SUBCHUNK_CHARS:
                    sub_texts = _semantic_split(seg_text, embed_fn)
                else:
                    # 无 embedding 或本身不长：整段作为一个子块
                    sub_texts = [seg_text]
                for st in sub_texts:
                    all_chunks.append(Chunk(
                        text=st, level="child", heading_path=heading_path,
                        parent_id=parent.chunk_id, chunk_index=idx,
                    ))
                    idx += 1

    return all_chunks


# ----------------------------- 自测/演示 -----------------------------
if __name__ == "__main__":
    # 一个假的 embedding：把文本 hash 成固定维度向量，仅用于无模型环境跑通流程。
    # 真实环境请替换为 BGE-M3 客户端的 embed_batch。
    import hashlib

    def fake_embed(texts: List[str]) -> List[List[float]]:
        vecs = []
        for t in texts:
            h = hashlib.md5(t.encode("utf-8")).digest()
            vecs.append([b / 255.0 for b in h])  # 16维假向量
        return vecs

    demo = """# 锂电池专利说明书

## 技术领域
本发明涉及锂离子电池领域，特别是一种高镍三元正极材料。

## 背景技术
现有技术中，NCM811 正极材料在快充条件下容易发生析锂现象。
析锂会导致容量快速衰减，循环寿命下降。
为解决此问题，本领域亟需一种新的改性方案。

### 现有方案缺陷
方案一存在成本高的问题。
方案二存在工艺复杂的问题。

## 实施例

### 实施例1
取 NCM811 材料 100g，比容量为 200mAh/g，工作电压 3.7V。
在 1C 倍率下循环 500 次后容量保持率为 85%。

| 参数 | 数值 | 单位 |
| --- | --- | --- |
| 比容量 | 200 | mAh/g |
| 电压 | 3.7 | V |
| 保持率 | 85 | % |
"""

    chunks = chunk_markdown(demo, embed_fn=fake_embed)
    print(f"共切出 {len(chunks)} 个块\n")
    for c in chunks:
        print(c)
