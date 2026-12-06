"""Preprocess, parse, and chunk the Ulysses legislative corpus.

Input records are JSONL objects with ``id`` or ``_id`` plus ``text``.  The
parser builds a navigable tree for legislative projects and emits hierarchical
chunks using the same multi-layer shape used by the Normas TCU parser.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


ORDINAL_CHARS = chr(0x00BA) + chr(0x00B0) + "oO"
SECTION_SIGN = chr(0x00A7)
DASH_CHARS = "-" + chr(0x2013) + chr(0x2014)
BULLET_CHARS = DASH_CHARS + chr(0x2022)


def _char_class(chars: str) -> str:
    return re.escape(chars)


ORD = _char_class(ORDINAL_CHARS)
DASH = _char_class(DASH_CHARS)
BULLET = _char_class(BULLET_CHARS)

ARTICLE_WORD = r"(?:A\s*r\s*t\.?|ART\.?)"
ARTICLE_SPLIT_WORD = r"(?:A\s*r\s*t\.?|ART\.?|Artigo)"
ARTICLE_PATTERN = re.compile(
    rf"^\s*(?:[{BULLET}]\s*)?"
    rf"(?P<label>{ARTICLE_WORD}\s*(?P<number>\d{{1,4}})"
    rf"(?:\s*(?:[{ORD}]|\.\s*[{ORD}]))?)"
    rf"\s*(?:[{DASH}]\s*)?(?:\.\s*)?"
    rf"(?P<body>.*)$"
)
ARTICLE_INLINE_PATTERN = re.compile(
    rf"(?<!\w)"
    rf"(?P<label>{ARTICLE_SPLIT_WORD}\s*(?P<number>\d{{1,4}})"
    rf"(?:\s*(?:[{ORD}]|\.\s*[{ORD}]))?)"
    rf"\s*(?:[{DASH}]\s*)?(?:\.\s*)?"
    rf"(?=\S|$)"
)
PARAGRAPH_PATTERN = re.compile(
    rf"^\s*(?P<label>(?:{re.escape(SECTION_SIGN)}\s*(?P<number>\d{{1,4}})"
    rf"(?:\s*(?:[{ORD}]|\.\s*[{ORD}]))?)|"
    rf"(?:Par(?:a|\u00e1)grafo\s+[u\u00fa]nico))"
    rf"\s*(?:[{DASH}.]\s*)?(?P<body>.*)$",
    re.IGNORECASE,
)
INCISO_PATTERN = re.compile(
    rf"^\s*(?P<label>[IVXLCDM]{{1,12}})\s*[{DASH}]\s*(?P<body>.*)$"
)
ALINEA_PATTERN = re.compile(r"^\s*(?P<label>[a-z])\)\s*(?P<body>.*)$")
ITEM_PATTERN = re.compile(r"^\s*(?P<label>\d{1,3})(?:\.|\))\s+(?P<body>.*)$")

HEADING_RANKS = {
    "part": 10,
    "book": 20,
    "title": 30,
    "chapter": 40,
    "section": 50,
    "subsection": 60,
    "grouping": 65,
    "article": 70,
    "paragraph": 80,
    "inciso": 90,
    "alinea": 100,
    "item": 110,
}

GROUPING_NODE_TYPES = frozenset(
    {"part", "book", "title", "chapter", "section", "subsection", "grouping"}
)
ENUMERATION_NODE_TYPES = frozenset({"inciso", "alinea", "item"})
DEFAULT_CHUNK_LAYERS = (
    "document",
    "document_component",
    "basic_unit_hierarchy",
    "basic_unit",
    "basic_unit_component",
    "enumeration",
)


@dataclass
class LegalNode:
    node_type: str
    label: str = ""
    text_parts: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent: Optional["LegalNode"] = field(default=None, repr=False, compare=False)
    children: List["LegalNode"] = field(default_factory=list)
    node_id: str = ""

    def add_child(self, child: "LegalNode") -> "LegalNode":
        child.parent = self
        self.children.append(child)
        return child

    def add_text(self, text: str) -> None:
        text = clean_spaces(text)
        if text:
            self.text_parts.append(text)

    @property
    def text(self) -> str:
        return "\n".join(part for part in self.text_parts if part)

    def to_dict(self, include_children: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "label": self.label,
            "text": self.text,
            "metadata": self.metadata,
        }
        if include_children:
            data["children"] = [child.to_dict(True) for child in self.children]
        return data


@dataclass
class DocumentTree:
    doc_key: str
    root: LegalNode
    metadata: Dict[str, Any] = field(default_factory=dict)
    parser_stats: Dict[str, Any] = field(default_factory=dict)
    _own_text_cache: Dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _branch_text_cache: Dict[int, str] = field(default_factory=dict, init=False, repr=False)

    def walk(
        self, start: Optional[LegalNode] = None, node_types: Optional[Sequence[str]] = None
    ) -> Iterator[LegalNode]:
        wanted = set(node_types) if node_types is not None else None
        node = start or self.root
        if wanted is None or node.node_type in wanted:
            yield node
        for child in node.children:
            yield from self.walk(child, node_types)

    def ancestors(self, node: LegalNode) -> List[LegalNode]:
        out: List[LegalNode] = []
        current = node.parent
        while current is not None:
            out.append(current)
            current = current.parent
        return list(reversed(out))

    def path(self, node: LegalNode) -> List[LegalNode]:
        return self.ancestors(node) + [node]

    def own_text(self, node: LegalNode) -> str:
        key = id(node)
        if key in self._own_text_cache:
            return self._own_text_cache[key]
        if node.node_type == "root":
            text = node.text
        elif node.node_type == "inciso":
            if node.text:
                text = clean_spaces(f"{node.label} - {node.text}")
            else:
                text = node.label.strip()
        else:
            chunks = [node.label.strip(), node.text.strip()]
            text = clean_spaces(" ".join(chunk for chunk in chunks if chunk))
        self._own_text_cache[key] = text
        return text

    def branch_text(self, node: LegalNode) -> str:
        key = id(node)
        if key in self._branch_text_cache:
            return self._branch_text_cache[key]
        pieces = [self.own_text(node)]
        for child in node.children:
            pieces.append(self.branch_text(child))
        text = "\n".join(piece for piece in pieces if piece)
        self._branch_text_cache[key] = text
        return text

    def main_text(self) -> str:
        pieces = [self.own_text(self.root)]
        for child in self.root.children:
            if child.node_type != "justificacao":
                pieces.append(self.branch_text(child))
        return "\n".join(piece for piece in pieces if piece)

    def extract(
        self,
        node: LegalNode,
        include_children: bool = True,
        include_ancestors: bool = True,
    ) -> str:
        pieces: List[str] = []
        if include_ancestors:
            pieces.extend(self.own_text(item) for item in self.ancestors(node))
        pieces.append(self.branch_text(node) if include_children else self.own_text(node))
        return "\n".join(piece for piece in pieces if piece)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_key": self.doc_key,
            "metadata": self.metadata,
            "parser_stats": self.parser_stats,
            "root": self.root.to_dict(True),
        }


@dataclass
class Marker:
    node_type: str
    label: str
    body: str
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)


def clean_spaces(text: str) -> str:
    text = (text or "").replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def fold_char(ch: str) -> str:
    if ch in (chr(0x00BA), chr(0x00B0)):
        return "O"
    return strip_accents(ch).upper()


def fold_text(text: str) -> str:
    return "".join(fold_char(ch) for ch in text or "")


def repair_mojibake(text: str) -> str:
    suspicious = sum(text.count(token) for token in ("Ã", "Â", "â€", "�"))
    if suspicious < 3:
        return text
    try:
        repaired = text.encode("latin1").decode("utf-8")
    except UnicodeError:
        return text
    repaired_suspicious = sum(repaired.count(token) for token in ("Ã", "Â", "â€", "�"))
    return repaired if repaired_suspicious < suspicious else text


def remove_signature_blocks(text: str) -> Tuple[str, Dict[str, int]]:
    lines = text.splitlines()
    out: List[str] = []
    removed_blocks = 0
    removed_lines = 0
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if re.fullmatch(r"\*[A-Z]{2}", stripped):
            lookahead = fold_text("\n".join(lines[index : index + 20]))
            if "ASSINADO ELETRONICAMENTE" not in lookahead and "VERIFICAR A ASSINATURA" not in lookahead:
                out.append(lines[index])
                index += 1
                continue
            removed_blocks += 1
            start = index
            index += 1
            while index < len(lines) and index - start < 90:
                folded = fold_text(lines[index].strip())
                prev = fold_text(lines[index - 1].strip()) if index - 1 >= start else ""
                prev2 = fold_text(lines[index - 2].strip()) if index - 2 >= start else ""
                index += 1
                if "MESA" in folded:
                    break
                if folded == "A" and prev == "ES" and ("M" in prev2 or prev2.endswith("- M")):
                    break
            removed_lines += index - start
            continue
        out.append(lines[index])
        index += 1
    return "\n".join(out), {"signature_blocks_removed": removed_blocks, "signature_lines_removed": removed_lines}


def remove_signature_fragments(text: str) -> Tuple[str, int]:
    patterns = (
        re.compile(
            r"""
            \*
            \s*C\s*D(?:\s*\d+)*\s*
            \*?(?:\s*Lex)?\s*
            .{0,800}?
            -\s*M
            (?:\s*e\s*s\s*a)?
            """,
            re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE,
        ),
        re.compile(
            r"""
            \*
            \s*C\s*D(?:\s*\d+)*\s*
            \*?(?:\s*Lex)?\s*
            .{0,800}?
            /\s*2\s*:\s*\d+
            """,
            re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE,
        ),
    )
    count = 0
    for pattern in patterns:
        text, removed = pattern.subn("\n", text)
        count += removed
    return text, count


def remove_orphan_cd_markers(text: str) -> Tuple[str, int]:
    pattern = re.compile(
        r"""
        \*
        \s*C\s*D(?:\s*\d+)*\s*
        \*
        """,
        re.IGNORECASE | re.MULTILINE | re.DOTALL | re.VERBOSE,
    )
    return pattern.subn(" ", text)


def normalize_pdf_text(raw_text: str) -> Tuple[str, Dict[str, int]]:
    text = repair_mojibake(raw_text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u00ad", "")
    text, stats = remove_signature_blocks(text)
    text, fragment_count = remove_signature_fragments(text)
    stats["signature_fragments_removed"] = fragment_count
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"(?im)^\s*Assinado eletronicamente.*$", " ", text)
    text = re.sub(r"(?im)^\s*Para verificar a assinatura.*$", " ", text)
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", " ", text)
    text = re.sub(r"\n(\d{1,3})(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ])", "\n", text)
    text = re.sub(r"([A-Za-zÀ-ÿ])-\n([A-Za-zÀ-ÿ])", r"\1-\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text, extra_fragment_count = remove_signature_fragments(text)
    stats["signature_fragments_removed"] += extra_fragment_count
    text, orphan_count = remove_orphan_cd_markers(text)
    stats["signature_orphan_markers_removed"] = orphan_count
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), stats


def is_sentence_end(text: str) -> bool:
    return bool(re.search(r'[.!?;:)"\']$', clean_spaces(text)))


def starts_new_paragraph(line: str) -> bool:
    line = clean_spaces(line)
    if not line:
        return False
    if parse_marker(line) is not None or is_justification_heading(line):
        return True
    folded = fold_text(line)
    if folded.startswith(("SALA DAS SESSOES", "SENHOR PRESIDENTE", "EXCELENTISSIMO")):
        return True
    return bool(re.match(r"^[A-ZÁÉÍÓÚÂÊÔÃÕÇ]", line))


def text_to_blocks(raw_text: str) -> Tuple[List[str], Dict[str, int]]:
    text, stats = normalize_pdf_text(raw_text)
    raw_lines = text.splitlines()
    blocks: List[str] = []
    buffer: List[str] = []

    def flush() -> None:
        if buffer:
            blocks.append(clean_spaces(" ".join(buffer)))
            buffer.clear()

    for raw_line in raw_lines:
        line = clean_spaces(raw_line)
        if not line:
            flush()
            continue
        if re.fullmatch(r"[A-Z]{1,3}", fold_text(line)) and len(line) <= 3:
            continue
        if buffer and (parse_marker(line) is not None or is_justification_heading(line)):
            flush()
        elif buffer and is_sentence_end(buffer[-1]) and starts_new_paragraph(line):
            flush()
        buffer.append(line)
    flush()

    return blocks, {**stats, "raw_line_count": len(raw_lines), "block_count": len(blocks)}


def preprocessed_text_to_blocks(text: str) -> List[str]:
    return [
        clean_spaces(part)
        for part in re.split(r"\n\s*\n+", text or "")
        if clean_spaces(part)
    ]


def record_to_blocks(row: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    if "preprocess_stats" in row:
        blocks = preprocessed_text_to_blocks(row.get("text", ""))
        stats = dict(row.get("preprocess_stats") or {})
        stats["preprocessed_input"] = True
        stats["block_count"] = len(blocks)
        return blocks, stats
    blocks, stats = text_to_blocks(row.get("text", ""))
    stats["preprocessed_input"] = False
    return blocks, stats


def normalize_article_label(number: str) -> str:
    value = int(number)
    if value <= 9:
        return f"Art. {value}{chr(0x00BA)}"
    return f"Art. {value}"


def normalize_paragraph_label(label: str, number: Optional[str]) -> str:
    folded = fold_text(label)
    if "PARAGRAFO UNICO" in folded:
        return "Paragrafo unico"
    if number is not None:
        value = int(number)
        if value <= 9:
            return f"{SECTION_SIGN} {value}{chr(0x00BA)}"
        return f"{SECTION_SIGN} {value}"
    return clean_spaces(label)


def normalize_inciso_label(label: str) -> str:
    return clean_spaces(label).upper()


def normalize_alinea_label(label: str) -> str:
    return clean_spaces(label).lower() + ")"


def normalize_item_label(label: str) -> str:
    return clean_spaces(label) + "."


def detect_heading(line: str) -> Optional[Marker]:
    line = clean_spaces(line)
    folded = re.sub(r"\s+", " ", fold_text(line)).strip()
    specs = [
        ("subsection", "SUBSECAO"),
        ("section", "SECAO"),
        ("chapter", "CAPITULO"),
        ("title", "TITULO"),
        ("book", "LIVRO"),
        ("part", "PARTE"),
    ]
    for node_type, keyword in specs:
        if folded == keyword or folded.startswith(keyword + " "):
            rest = line[len(line) - len(folded[len(keyword) :].lstrip()) :].strip()
            match = re.match(r"^([^\s]+)(?:\s+(.*))?$", rest)
            if match and re.match(r"^[IVXLCDM]+$", fold_text(match.group(1))):
                label = f"{keyword.title()} {match.group(1).upper()}"
                body = clean_spaces(match.group(2) or "")
            else:
                label = line
                body = ""
            return Marker(node_type, label, body, HEADING_RANKS[node_type])
    grouping_prefixes = (
        "DISPOSICOES PRELIMINARES",
        "DISPOSICOES GERAIS",
        "DISPOSICOES FINAIS",
        "DISPOSICOES TRANSITORIAS",
        "DISPOSICOES FINAIS E TRANSITORIAS",
    )
    if any(folded.startswith(prefix) for prefix in grouping_prefixes):
        return Marker("grouping", line, "", HEADING_RANKS["grouping"])
    return None


def parse_marker(line: str) -> Optional[Marker]:
    line = clean_spaces(line)
    heading = detect_heading(line)
    if heading is not None:
        return heading
    match = ARTICLE_PATTERN.match(line)
    if match:
        return Marker(
            "article",
            normalize_article_label(match.group("number")),
            clean_spaces(match.group("body")),
            HEADING_RANKS["article"],
            {"number": int(match.group("number"))},
        )
    match = PARAGRAPH_PATTERN.match(line)
    if match:
        return Marker(
            "paragraph",
            normalize_paragraph_label(match.group("label"), match.group("number")),
            clean_spaces(match.group("body")),
            HEADING_RANKS["paragraph"],
            {"number": int(match.group("number")) if match.group("number") else None},
        )
    match = INCISO_PATTERN.match(line)
    if match:
        return Marker(
            "inciso",
            normalize_inciso_label(match.group("label")),
            clean_spaces(match.group("body")),
            HEADING_RANKS["inciso"],
            {"roman": normalize_inciso_label(match.group("label"))},
        )
    match = ALINEA_PATTERN.match(line)
    if match:
        return Marker(
            "alinea",
            normalize_alinea_label(match.group("label")),
            clean_spaces(match.group("body")),
            HEADING_RANKS["alinea"],
            {"letter": match.group("label").lower()},
        )
    match = ITEM_PATTERN.match(line)
    if match:
        return Marker(
            "item",
            normalize_item_label(match.group("label")),
            clean_spaces(match.group("body")),
            HEADING_RANKS["item"],
            {"number": int(match.group("label"))},
        )
    return None


def is_justification_heading(line: str) -> bool:
    folded = re.sub(r"\s+", " ", fold_text(clean_spaces(line))).strip()
    return folded in {"JUSTIFICACAO", "JUSTIFICATIVA"} or folded.startswith(
        ("JUSTIFICACAO ", "JUSTIFICATIVA ")
    )


def split_justification(blocks: List[str]) -> Tuple[List[str], Optional[Tuple[str, List[str]]]]:
    for index, block in enumerate(blocks):
        if not is_justification_heading(block):
            continue
        folded = fold_text(block)
        label = "Justificacao" if "JUSTIFICACAO" in folded else "Justificativa"
        remainder = re.sub(
            r"^\s*justifica(?:cao|c(?:a|ã)o|ção|tiva)\s*[:\-]?\s*",
            "",
            block,
            flags=re.IGNORECASE,
        )
        just_blocks = []
        if clean_spaces(remainder) and not is_justification_heading(remainder):
            just_blocks.append(clean_spaces(remainder))
        just_blocks.extend(blocks[index + 1 :])
        return blocks[:index], (label, just_blocks)
    return blocks, None


def split_collapsed_article_blocks(blocks: List[str]) -> Tuple[List[str], int]:
    expanded: List[str] = []
    split_count = 0
    for block in blocks:
        parts = split_collapsed_article_block(block)
        if len(parts) > 1:
            split_count += len(parts) - 1
        expanded.extend(parts)
    return expanded, split_count


def split_collapsed_article_block(block: str) -> List[str]:
    block = clean_spaces(block)
    if not block:
        return []
    trigger = re.search(r"\b(?:decreta|resolve)\s*:", block, re.IGNORECASE)
    if trigger is None and not ARTICLE_PATTERN.match(block):
        return [block]
    first_article = ARTICLE_INLINE_PATTERN.search(block, trigger.end() if trigger else 0)
    if first_article is None:
        return [block]
    starts = [match.start() for match in ARTICLE_INLINE_PATTERN.finditer(block[first_article.start() :])]
    starts = [first_article.start() + start for start in starts]
    if len(starts) <= 1 and first_article.start() == 0:
        return [block]
    parts: List[str] = []
    prefix = clean_spaces(block[: starts[0]])
    if prefix:
        parts.append(prefix)
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(block)
        parts.append(clean_spaces(block[start:end]))
    return [part for part in parts if part]


def is_article_block(block: str) -> bool:
    marker = parse_marker(block)
    return marker is not None and marker.node_type == "article"


def has_ancestor(stack: List[LegalNode], node_type: str) -> bool:
    return any(node.node_type == node_type for node in stack)


def marker_has_required_context(marker: Marker, stack: List[LegalNode]) -> bool:
    if marker.node_type == "paragraph":
        return has_ancestor(stack, "article")
    if marker.node_type == "inciso":
        return has_ancestor(stack, "article")
    if marker.node_type == "alinea":
        return has_ancestor(stack, "inciso")
    if marker.node_type == "item":
        return has_ancestor(stack, "alinea")
    return True


def parent_for_marker(root: LegalNode, stack: List[LegalNode], marker: Marker) -> LegalNode:
    for node in reversed(stack):
        if HEADING_RANKS.get(node.node_type, 0) < marker.rank:
            return node
    return root


def reset_stack(stack: List[LegalNode], new_node: LegalNode) -> List[LegalNode]:
    new_rank = HEADING_RANKS.get(new_node.node_type, 0)
    kept = [node for node in stack if HEADING_RANKS.get(node.node_type, 0) < new_rank]
    kept.append(new_node)
    return kept


def record_id(row: Dict[str, Any]) -> str:
    return str(row.get("id") or row.get("_id") or row.get("title") or "")


def record_metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    doc_id = record_id(row)
    return {
        "id": doc_id,
        "title": row.get("title", doc_id),
        "source_id_field": "id" if "id" in row else "_id" if "_id" in row else "",
    }


def parse_document(row: Dict[str, Any]) -> DocumentTree:
    metadata = record_metadata(row)
    doc_key = metadata["id"]
    root = LegalNode("root", label=metadata.get("title", doc_key), metadata=metadata)
    if metadata.get("title"):
        root.add_text(metadata["title"])

    blocks, preprocess_stats = record_to_blocks(row)
    main_blocks, justification = split_justification(blocks)
    main_blocks, collapsed_splits = split_collapsed_article_blocks(main_blocks)
    article_blocks = [block for block in main_blocks if is_article_block(block)]

    parser_stats: Dict[str, Any] = {
        **preprocess_stats,
        "structured": bool(article_blocks),
        "article_count": len(article_blocks),
        "collapsed_splits": collapsed_splits,
        "has_justificacao": justification is not None,
    }

    if not article_blocks:
        for block in main_blocks:
            root.add_text(block)
    else:
        stack: List[LegalNode] = [root]
        current: LegalNode = root
        for block in main_blocks:
            marker = parse_marker(block)
            if marker is None or not marker_has_required_context(marker, stack):
                current.add_text(block)
                continue
            parent = parent_for_marker(root, stack, marker)
            node = parent.add_child(
                LegalNode(marker.node_type, marker.label, metadata=marker.metadata)
            )
            if marker.body:
                node.add_text(marker.body)
            current = node
            stack = reset_stack(stack, node)

    if justification is not None:
        label, just_blocks = justification
        just_node = root.add_child(LegalNode("justificacao", label=label))
        for block in just_blocks:
            just_node.add_text(block)

    tree = DocumentTree(doc_key, root, metadata, parser_stats)
    assign_node_ids(tree)
    return tree


def assign_node_ids(tree: DocumentTree) -> None:
    counters: Dict[str, int] = {}
    for node in tree.walk():
        if node.node_type == "root":
            node.node_id = "root"
            continue
        counters[node.node_type] = counters.get(node.node_type, 0) + 1
        node.node_id = f"{node.node_type}-{counters[node.node_type]:04d}"


def node_from_dict(data: Dict[str, Any], parent: Optional[LegalNode] = None) -> LegalNode:
    node = LegalNode(
        node_type=data.get("node_type", ""),
        label=data.get("label", ""),
        text_parts=[data.get("text", "")] if data.get("text", "") else [],
        metadata=data.get("metadata") or {},
        parent=parent,
        node_id=data.get("node_id", ""),
    )
    for child_data in data.get("children") or []:
        node.children.append(node_from_dict(child_data, node))
    return node


def tree_from_dict(data: Dict[str, Any]) -> DocumentTree:
    root = node_from_dict(data["root"])
    tree = DocumentTree(
        doc_key=data.get("doc_key") or (data.get("metadata") or {}).get("id", ""),
        root=root,
        metadata=data.get("metadata") or {},
        parser_stats=data.get("parser_stats") or {},
    )
    return tree


def row_is_tree(row: Dict[str, Any]) -> bool:
    return isinstance(row.get("root"), dict) and "doc_key" in row


def row_is_preprocessed(row: Dict[str, Any]) -> bool:
    return "preprocess_stats" in row and "text" in row


def iter_rows(jsonl_path: str | Path) -> Iterator[Dict[str, Any]]:
    with Path(jsonl_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def iter_document_trees(jsonl_path: str | Path) -> Iterator[DocumentTree]:
    for row in iter_rows(jsonl_path):
        if row_is_tree(row):
            yield tree_from_dict(row)
        else:
            yield parse_document(row)


def node_path_labels(tree: DocumentTree, node: LegalNode) -> List[str]:
    return [item.label or item.node_type for item in tree.path(node)]


def node_path_types(tree: DocumentTree, node: LegalNode) -> List[str]:
    return [item.node_type for item in tree.path(node)]


def chunk_text_join(parts: Iterable[str]) -> str:
    return "\n".join(part for part in (clean_spaces(item) for item in parts) if part)


def is_enactment_formula(text: str) -> bool:
    folded = re.sub(r"\s+", " ", fold_text(text)).strip().rstrip(":")
    patterns = (
        r"^(?:O|A)\s+CONGRESSO\s+NACIONAL\s+(?:DECRETA|RESOLVE)$",
        r"^AS\s+SEGUINTES\s+EMENDAS?\s+AO\s+PROJETO.*$",
        r"^O\s+PODER\s+LEGISLATIVO\s+DECRETA$",
        r"^A\s+CAMARA\s+DOS\s+DEPUTADOS\s+(?:DECRETA|RESOLVE)$",
    )
    return any(re.match(pattern, folded) for pattern in patterns)


def remove_enactment_formula_from_context(text: str) -> str:
    patterns = (
        r"\b(?:O|A)\s+Congresso\s+Nacional\s+(?:decreta|resolve):?\s*$",
        r"\bO\s+Poder\s+Legislativo\s+decreta:?\s*$",
        r"\bA\s+C[aâ]mara\s+dos\s+Deputados\s+(?:decreta|resolve):?\s*$",
    )
    cleaned = text
    for pattern in patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return clean_spaces(cleaned)


def root_context_text(tree: DocumentTree) -> str:
    title = clean_spaces(tree.metadata.get("title", ""))
    doc_key = clean_spaces(tree.doc_key)
    parts = []
    for part in tree.own_text(tree.root).split("\n"):
        part = clean_spaces(part)
        if not part:
            continue
        if part in {title, doc_key}:
            continue
        part = remove_enactment_formula_from_context(part)
        if not part:
            continue
        if is_enactment_formula(part):
            continue
        parts.append(part)
    return "\n".join(parts)


def context_node_text(tree: DocumentTree, node: LegalNode) -> str:
    if node.node_type == "root":
        return root_context_text(tree)
    return tree.own_text(node)


def main_text_for_chunk(tree: DocumentTree) -> str:
    pieces = [root_context_text(tree)]
    for child in tree.root.children:
        if child.node_type != "justificacao":
            pieces.append(tree.branch_text(child))
    return "\n".join(piece for piece in pieces if piece)


def document_chunk_id(tree: DocumentTree) -> str:
    return f"{tree.doc_key}::document::root"


def main_text_chunk_id(tree: DocumentTree) -> str:
    return f"{tree.doc_key}::document_component::main_text"


def justification_chunk_id(tree: DocumentTree, node: LegalNode) -> str:
    return f"{tree.doc_key}::document_component::{node.node_id}"


def node_chunk_id(tree: DocumentTree, layer: str, node: LegalNode) -> str:
    return f"{tree.doc_key}::{layer}::{node.node_id}"


def caput_chunk_id(tree: DocumentTree, article: LegalNode) -> str:
    return f"{tree.doc_key}::basic_unit_component::{article.node_id}::caput"


def chunk_ancestor_node_ids(tree: DocumentTree, node: LegalNode) -> List[str]:
    return [item.node_id for item in tree.ancestors(node)]


def chunk_covered_node_ids(tree: DocumentTree, node: LegalNode) -> List[str]:
    return [item.node_id for item in tree.walk(node)]


def nearest_ancestor(node: LegalNode, node_types: Iterable[str]) -> Optional[LegalNode]:
    wanted = set(node_types)
    current = node.parent
    while current is not None:
        if current.node_type in wanted:
            return current
        current = current.parent
    return None


def nearest_article(node: LegalNode) -> Optional[LegalNode]:
    return nearest_ancestor(node, {"article"})


def closest_parent_group_or_component_chunk_id(tree: DocumentTree, node: LegalNode) -> str:
    parent = node.parent
    while parent is not None:
        if parent.node_type in GROUPING_NODE_TYPES:
            return node_chunk_id(tree, "basic_unit_hierarchy", parent)
        parent = parent.parent
    return main_text_chunk_id(tree)


def article_context_nodes(tree: DocumentTree, article: LegalNode) -> List[LegalNode]:
    return [
        node
        for node in tree.ancestors(article)
        if node.node_type == "root" or node.node_type in GROUPING_NODE_TYPES
    ]


def context_for_article(tree: DocumentTree, article: LegalNode) -> str:
    return chunk_text_join(context_node_text(tree, node) for node in article_context_nodes(tree, article))


def context_for_grouping(tree: DocumentTree, node: LegalNode) -> str:
    context_nodes = [
        item
        for item in tree.ancestors(node)
        if item.node_type == "root" or item.node_type in GROUPING_NODE_TYPES
    ]
    return chunk_text_join(context_node_text(tree, item) for item in context_nodes)


def context_for_paragraph(tree: DocumentTree, paragraph: LegalNode) -> str:
    article = nearest_article(paragraph)
    if article is None:
        return context_for_grouping(tree, paragraph)
    return context_for_article(tree, article)


def enumeration_context_nodes(tree: DocumentTree, node: LegalNode) -> List[LegalNode]:
    ancestors = tree.ancestors(node)
    context: List[LegalNode] = []
    article: Optional[LegalNode] = None
    paragraph: Optional[LegalNode] = None
    for ancestor in ancestors:
        if ancestor.node_type == "root" or ancestor.node_type in GROUPING_NODE_TYPES:
            context.append(ancestor)
        elif ancestor.node_type == "article":
            article = ancestor
        elif ancestor.node_type == "paragraph":
            paragraph = ancestor
        elif ancestor.node_type in ENUMERATION_NODE_TYPES:
            context.append(ancestor)
    if article is not None:
        insert_at = 0
        while insert_at < len(context) and (
            context[insert_at].node_type == "root"
            or context[insert_at].node_type in GROUPING_NODE_TYPES
        ):
            insert_at += 1
        context.insert(insert_at, article)
    if paragraph is not None:
        insert_at = context.index(article) + 1 if article in context else len(context)
        context.insert(insert_at, paragraph)
    return context


def context_for_enumeration(tree: DocumentTree, node: LegalNode) -> str:
    return chunk_text_join(context_node_text(tree, item) for item in enumeration_context_nodes(tree, node))


def enumeration_expansion_nodes(node: LegalNode) -> List[LegalNode]:
    result = [node]
    for child in node.children:
        if child.node_type in ENUMERATION_NODE_TYPES:
            result.extend(enumeration_expansion_nodes(child))
    return result


def enumeration_expansion_text(tree: DocumentTree, node: LegalNode) -> str:
    return "\n".join(tree.own_text(item) for item in enumeration_expansion_nodes(node))


def format_context_prefix(context_text: str) -> str:
    context_text = clean_spaces(context_text)
    if not context_text:
        return ""
    parts = [clean_spaces(part) for part in context_text.split("\n") if clean_spaces(part)]
    return "[ " + " | ".join(parts) + " ]"


def make_hierarchical_chunk(
    tree: DocumentTree,
    *,
    chunk_id: str,
    layer: str,
    node_type: str,
    label: str,
    content_text: str,
    context_text: str = "",
    node_id: str = "",
    parent_chunk_id: Optional[str] = None,
    path: Optional[List[str]] = None,
    path_types: Optional[List[str]] = None,
    ancestor_node_ids: Optional[List[str]] = None,
    covered_node_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    formatted_context = format_context_prefix(context_text)
    content_text = clean_spaces(content_text)
    text = f"{formatted_context} {content_text}" if formatted_context else content_text
    return {
        "chunk_id": chunk_id,
        "doc_key": tree.doc_key,
        "layer": layer,
        "node_type": node_type,
        "node_id": node_id,
        "label": label,
        "parent_chunk_id": parent_chunk_id,
        "path": path or [],
        "path_types": path_types or [],
        "ancestor_node_ids": ancestor_node_ids or [],
        "covered_node_ids": covered_node_ids or [],
        "context_text": context_text,
        "content_text": content_text,
        "text": text,
        "metadata": tree.metadata,
        "parser_stats": tree.parser_stats,
    }


def iter_hierarchical_chunks(
    tree: DocumentTree, layers: Optional[Sequence[str]] = None
) -> Iterator[Dict[str, Any]]:
    wanted = set(layers or DEFAULT_CHUNK_LAYERS)
    seen_texts: set[str] = set()

    def yield_if_new(chunk: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        normalized_text = clean_spaces(chunk["text"])
        if not normalized_text or normalized_text in seen_texts:
            return
        seen_texts.add(normalized_text)
        yield chunk

    root_text = tree.branch_text(tree.root)
    main_text = main_text_for_chunk(tree)

    if "document" in wanted:
        yield from yield_if_new(
            make_hierarchical_chunk(
                tree,
                chunk_id=document_chunk_id(tree),
                layer="document",
                node_type="document",
                node_id=tree.root.node_id,
                label=tree.root.label,
                content_text=root_text,
                path=[tree.root.label or "document"],
                path_types=["document"],
                covered_node_ids=chunk_covered_node_ids(tree, tree.root),
            )
        )

    if "document_component" in wanted:
        yield from yield_if_new(
            make_hierarchical_chunk(
                tree,
                chunk_id=main_text_chunk_id(tree),
                layer="document_component",
                node_type="main_text",
                node_id=tree.root.node_id,
                label="Texto principal",
                parent_chunk_id=document_chunk_id(tree),
                content_text=main_text,
                path=[tree.root.label or "document", "Texto principal"],
                path_types=["document", "document_component"],
                covered_node_ids=[
                    node.node_id
                    for node in tree.walk()
                    if node.node_type != "justificacao"
                ],
            )
        )

        for node in tree.walk(node_types=["justificacao"]):
            yield from yield_if_new(
                make_hierarchical_chunk(
                    tree,
                    chunk_id=justification_chunk_id(tree, node),
                    layer="document_component",
                    node_type="justificacao",
                    node_id=node.node_id,
                    label=node.label,
                    parent_chunk_id=document_chunk_id(tree),
                    context_text=root_context_text(tree),
                    content_text=tree.branch_text(node),
                    path=node_path_labels(tree, node),
                    path_types=node_path_types(tree, node),
                    ancestor_node_ids=chunk_ancestor_node_ids(tree, node),
                    covered_node_ids=chunk_covered_node_ids(tree, node),
                )
            )

    for node in tree.walk():
        if node.node_type in GROUPING_NODE_TYPES and "basic_unit_hierarchy" in wanted:
            yield from yield_if_new(
                make_hierarchical_chunk(
                    tree,
                    chunk_id=node_chunk_id(tree, "basic_unit_hierarchy", node),
                    layer="basic_unit_hierarchy",
                    node_type=node.node_type,
                    node_id=node.node_id,
                    label=node.label,
                    parent_chunk_id=closest_parent_group_or_component_chunk_id(tree, node),
                    context_text=context_for_grouping(tree, node),
                    content_text=tree.branch_text(node),
                    path=node_path_labels(tree, node),
                    path_types=node_path_types(tree, node),
                    ancestor_node_ids=chunk_ancestor_node_ids(tree, node),
                    covered_node_ids=chunk_covered_node_ids(tree, node),
                )
            )

        if node.node_type == "article":
            article_context = context_for_article(tree, node)
            article_path = node_path_labels(tree, node)
            article_path_types = node_path_types(tree, node)
            if "basic_unit" in wanted:
                yield from yield_if_new(
                    make_hierarchical_chunk(
                        tree,
                        chunk_id=node_chunk_id(tree, "basic_unit", node),
                        layer="basic_unit",
                        node_type="article",
                        node_id=node.node_id,
                        label=node.label,
                        parent_chunk_id=closest_parent_group_or_component_chunk_id(tree, node),
                        context_text=article_context,
                        content_text=tree.branch_text(node),
                        path=article_path,
                        path_types=article_path_types,
                        ancestor_node_ids=chunk_ancestor_node_ids(tree, node),
                        covered_node_ids=chunk_covered_node_ids(tree, node),
                    )
                )
            if "basic_unit_component" in wanted and tree.own_text(node):
                yield from yield_if_new(
                    make_hierarchical_chunk(
                        tree,
                        chunk_id=caput_chunk_id(tree, node),
                        layer="basic_unit_component",
                        node_type="caput",
                        node_id=f"{node.node_id}::caput",
                        label=f"{node.label} caput",
                        parent_chunk_id=node_chunk_id(tree, "basic_unit", node),
                        context_text=article_context,
                        content_text=enumeration_expansion_text(tree, node),
                        path=article_path + ["caput"],
                        path_types=article_path_types + ["caput"],
                        ancestor_node_ids=chunk_ancestor_node_ids(tree, node),
                        covered_node_ids=[node.node_id],
                    )
                )

        if node.node_type == "paragraph" and "basic_unit_component" in wanted:
            article = nearest_article(node)
            yield from yield_if_new(
                make_hierarchical_chunk(
                    tree,
                    chunk_id=node_chunk_id(tree, "basic_unit_component", node),
                    layer="basic_unit_component",
                    node_type="paragraph",
                    node_id=node.node_id,
                    label=node.label,
                    parent_chunk_id=(
                        node_chunk_id(tree, "basic_unit", article)
                        if article is not None
                        else main_text_chunk_id(tree)
                    ),
                    context_text=context_for_paragraph(tree, node),
                    content_text=tree.branch_text(node),
                    path=node_path_labels(tree, node),
                    path_types=node_path_types(tree, node),
                    ancestor_node_ids=chunk_ancestor_node_ids(tree, node),
                    covered_node_ids=chunk_covered_node_ids(tree, node),
                )
            )

        if node.node_type in ENUMERATION_NODE_TYPES and "enumeration" in wanted:
            parent_chunk = main_text_chunk_id(tree)
            parent = node.parent
            if parent is not None:
                if parent.node_type == "article":
                    parent_chunk = caput_chunk_id(tree, parent)
                elif parent.node_type == "paragraph":
                    parent_chunk = node_chunk_id(tree, "basic_unit_component", parent)
                elif parent.node_type in ENUMERATION_NODE_TYPES:
                    parent_chunk = node_chunk_id(tree, "enumeration", parent)
            yield from yield_if_new(
                make_hierarchical_chunk(
                    tree,
                    chunk_id=node_chunk_id(tree, "enumeration", node),
                    layer="enumeration",
                    node_type=node.node_type,
                    node_id=node.node_id,
                    label=node.label,
                    parent_chunk_id=parent_chunk,
                    context_text=context_for_enumeration(tree, node),
                    content_text=tree.branch_text(node),
                    path=node_path_labels(tree, node),
                    path_types=node_path_types(tree, node),
                    ancestor_node_ids=chunk_ancestor_node_ids(tree, node),
                    covered_node_ids=chunk_covered_node_ids(tree, node),
                )
            )


def preprocess_record(row: Dict[str, Any]) -> Dict[str, Any]:
    if row_is_preprocessed(row):
        return row
    blocks, stats = text_to_blocks(row.get("text", ""))
    metadata = record_metadata(row)
    return {
        "id": metadata["id"],
        "title": metadata["title"],
        "text": "\n\n".join(blocks),
        "preprocess_stats": stats,
    }


def audit_tree(tree: DocumentTree) -> Dict[str, Any]:
    return {
        "doc_key": tree.doc_key,
        "title": tree.metadata.get("title", ""),
        "structured": tree.parser_stats.get("structured", False),
        "article_count": tree.parser_stats.get("article_count", 0),
        "has_justificacao": tree.parser_stats.get("has_justificacao", False),
        "signature_blocks_removed": tree.parser_stats.get("signature_blocks_removed", 0),
        "signature_fragments_removed": tree.parser_stats.get("signature_fragments_removed", 0),
        "signature_orphan_markers_removed": tree.parser_stats.get("signature_orphan_markers_removed", 0),
        "block_count": tree.parser_stats.get("block_count", 0),
        "node_counts": count_nodes(tree),
    }


def count_nodes(tree: DocumentTree) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for node in tree.walk():
        counts[node.node_type] = counts.get(node.node_type, 0) + 1
    return counts


def write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def command_preprocess(args: argparse.Namespace) -> int:
    count = write_jsonl(args.out, (preprocess_record(row) for row in iter_rows(args.jsonl_path)))
    print(f"Wrote {count} preprocessed records to {args.out}")
    return 0


def command_parse(args: argparse.Namespace) -> int:
    count = write_jsonl(args.out, (tree.to_dict() for tree in iter_document_trees(args.jsonl_path)))
    print(f"Wrote {count} document trees to {args.out}")
    return 0


def command_chunks(args: argparse.Namespace) -> int:
    layers = [item.strip() for item in args.layers.split(",") if item.strip()]
    unknown_layers = sorted(set(layers) - set(DEFAULT_CHUNK_LAYERS))
    if unknown_layers:
        raise ValueError(
            "Unknown chunk layer(s): "
            + ", ".join(unknown_layers)
            + ". Valid layers: "
            + ", ".join(DEFAULT_CHUNK_LAYERS)
        )

    def records() -> Iterator[Dict[str, Any]]:
        for tree in iter_document_trees(args.jsonl_path):
            yield from iter_hierarchical_chunks(tree, layers)

    count = write_jsonl(args.out, records())
    print(f"Wrote {count} hierarchical chunks to {args.out}")
    return 0


def command_audit(args: argparse.Namespace) -> int:
    count = write_jsonl(args.out, (audit_tree(tree) for tree in iter_document_trees(args.jsonl_path)))
    print(f"Wrote {count} audit records to {args.out}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    preprocess_cmd = subparsers.add_parser("preprocess", help="Export cleaned text records.")
    preprocess_cmd.add_argument("jsonl_path")
    preprocess_cmd.add_argument("--out", required=True)
    preprocess_cmd.set_defaults(func=command_preprocess)

    parse_cmd = subparsers.add_parser("parse", help="Export parsed trees as JSONL.")
    parse_cmd.add_argument("jsonl_path")
    parse_cmd.add_argument("--out", required=True)
    parse_cmd.set_defaults(func=command_parse)

    chunks_cmd = subparsers.add_parser("chunks", help="Export multi-layer chunks as JSONL.")
    chunks_cmd.add_argument("jsonl_path")
    chunks_cmd.add_argument("--out", required=True)
    chunks_cmd.add_argument(
        "--layers",
        default=",".join(DEFAULT_CHUNK_LAYERS),
        help="Comma-separated hierarchical layers to export.",
    )
    chunks_cmd.set_defaults(func=command_chunks)

    audit_cmd = subparsers.add_parser("audit", help="Audit preprocessing and tree parsing.")
    audit_cmd.add_argument("jsonl_path")
    audit_cmd.add_argument("--out", required=True)
    audit_cmd.set_defaults(func=command_audit)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
