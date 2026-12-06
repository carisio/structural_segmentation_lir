"""Build navigable legal-structure trees for the Normas TCU dataset.

The parser is intentionally conservative: an article marker is the only
required sign that a document has legal structure. Higher-level headings are
kept when found, but documents without articles become a single root node.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:
    from lxml import html as lxml_html
except Exception:  # pragma: no cover - exercised only when lxml is unavailable.
    lxml_html = None


CSV_FIELD_LIMIT = 2**31 - 1
ORDINAL_CHARS = chr(0x00BA) + chr(0x00B0) + "oO"
SECTION_SIGN = chr(0x00A7)
DASH_CHARS = "-" + chr(0x2013) + chr(0x2014)
BULLET_CHARS = DASH_CHARS + chr(0x2022)


def _char_class(chars: str) -> str:
    return re.escape(chars)


ORD = _char_class(ORDINAL_CHARS)
DASH = _char_class(DASH_CHARS)
BULLET = _char_class(BULLET_CHARS)

ARTICLE_WORD = r"(?:[Aa]\s*[Rr]\s*[Tt]\.?|[Aa]rtigo)"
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

BR_PATTERN = re.compile(r"<br\s*/?>", re.IGNORECASE)
TAG_PATTERN = re.compile(r"<[^>]+>")
P_PATTERN = re.compile(r"<p\b[^>]*>(.*?)</p>", re.IGNORECASE | re.DOTALL)
LI_PATTERN = re.compile(r"<li\b[^>]*>(.*?)</li>", re.IGNORECASE | re.DOTALL)
TR_PATTERN = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
TD_TH_PATTERN = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)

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

DOC_METADATA_FIELDS = (
    "KEY",
    "UNIDADEBASICAAUTORA",
    "ORIGEM",
    "NUMNORMA",
    "ANONORMA",
    "TIPONORMA",
    "TITULO",
    "ASSUNTO",
    "DATAINICIOVIGENCIA",
    "DATAFIMVIGENCIA",
    "SITUACAO",
    "TEMA",
    "TAGSVCE",
    "NORMARELACIONADA",
)


@dataclass
class LegalNode:
    """A node in a legal document tree."""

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
    """A parsed legal document with navigation and extraction helpers."""

    doc_key: str
    root: LegalNode
    metadata: Dict[str, Any] = field(default_factory=dict)
    parser_stats: Dict[str, Any] = field(default_factory=dict)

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
        if node.node_type == "root":
            return node.text
        if node.node_type == "inciso":
            if node.text:
                return clean_spaces(f"{node.label} - {node.text}")
            return node.label.strip()
        chunks = [node.label.strip(), node.text.strip()]
        return clean_spaces(" ".join(chunk for chunk in chunks if chunk))

    def branch_text(self, node: LegalNode) -> str:
        pieces = [self.own_text(item) for item in self.walk(node)]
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


def fold_with_map(text: str) -> Tuple[str, List[int]]:
    folded: List[str] = []
    index_map: List[int] = []
    for index, ch in enumerate(text):
        replacement = fold_char(ch)
        for out_ch in replacement:
            folded.append(out_ch)
            index_map.append(index)
    return "".join(folded), index_map


def fold_text(text: str) -> str:
    return "".join(fold_char(ch) for ch in text or "")


def html_fragment_to_blocks(raw_html: str) -> List[str]:
    """Extract text blocks while preserving paragraph/list/table row boundaries."""

    raw_html = raw_html or ""
    if not raw_html.strip():
        return []

    fast_blocks = regex_html_to_blocks(raw_html)
    if fast_blocks:
        return fast_blocks

    if lxml_html is not None:
        try:
            root = lxml_html.fragment_fromstring(raw_html, create_parent="div")
            blocks = _lxml_blocks(root)
            if blocks:
                return blocks
        except Exception:
            pass

    return regex_html_to_blocks(raw_html)


def _lxml_text(element: Any) -> str:
    pieces: List[str] = []

    def visit(node: Any) -> None:
        if node.text:
            pieces.append(node.text)
        for child in node:
            tag = (getattr(child, "tag", "") or "").lower()
            if tag == "br":
                pieces.append("\n")
            elif tag in {"script", "style", "meta", "head"}:
                pass
            else:
                visit(child)
            if child.tail:
                pieces.append(child.tail)

    visit(element)
    return html.unescape("".join(pieces))


def _split_lines(text: str) -> List[str]:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return [clean_spaces(line) for line in text.split("\n") if clean_spaces(line)]


def _lxml_blocks(root: Any) -> List[str]:
    primary_tags = {"p", "li"}
    table_tags = {"tr"}
    blocks: List[str] = []
    seen_primary = False

    for element in root.iter():
        tag = (getattr(element, "tag", "") or "").lower()
        if tag in {"script", "style", "meta", "head"}:
            continue
        if tag in primary_tags:
            seen_primary = True
            blocks.extend(_split_lines(_lxml_text(element)))

    if not seen_primary:
        for element in root.iter():
            tag = (getattr(element, "tag", "") or "").lower()
            if tag in table_tags:
                blocks.extend(_split_lines(_lxml_text(element)))

    if blocks:
        return blocks

    return _split_lines(_lxml_text(root))


def regex_html_to_blocks(raw_html: str) -> List[str]:
    parts = P_PATTERN.findall(raw_html) + LI_PATTERN.findall(raw_html)
    if not parts:
        table_rows = []
        for row in TR_PATTERN.findall(raw_html):
            cells = TD_TH_PATTERN.findall(row)
            table_rows.append(" | ".join(cells) if cells else row)
        parts = table_rows

    if parts:
        blocks: List[str] = []
        for part in parts:
            blocks.extend(_split_lines(strip_tags_preserve_breaks(part)))
        return blocks

    return _split_lines(strip_tags_preserve_breaks(raw_html))


def strip_tags_preserve_breaks(text: str) -> str:
    text = BR_PATTERN.sub("\n", text or "")
    text = TAG_PATTERN.sub(" ", text)
    return html.unescape(text)


def normalize_article_label(number: str) -> str:
    value = int(number)
    if value <= 9:
        return f"Art. {value}{chr(0x00BA)}"
    return f"Art. {value}"


def normalize_paragraph_label(label: str, number: Optional[str]) -> str:
    folded = fold_text(label)
    if "PARAGRAFO UNICO" in folded:
        return "Par\u00e1grafo \u00fanico"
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
    folded = fold_text(line)
    folded = re.sub(r"\s+", " ", folded).strip()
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
                if node_type in {"section", "subsection"}:
                    label = label.capitalize()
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


def row_metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    return {key.lower(): row.get(key, "") for key in DOC_METADATA_FIELDS if key in row}


def title_text(row: Dict[str, Any]) -> List[str]:
    pieces = []
    title = clean_spaces(row.get("TITULO", ""))
    subject = clean_spaces(row.get("ASSUNTO", ""))
    if title:
        pieces.append(title)
    if subject and subject != title:
        pieces.append(subject)
    return pieces


def origin_tokens(origin: str) -> List[str]:
    folded = fold_text(origin)
    return re.findall(r"[A-Z0-9]{2,}", folded)


def type_pattern(tiponorma: str) -> str:
    tokens = re.findall(r"[A-Z0-9]+", fold_text(tiponorma))
    return r"\s+".join(re.escape(token) for token in tokens) if tokens else r"[A-Z]+"


def find_target_heading_start(text: str, row: Dict[str, Any]) -> Optional[int]:
    num = clean_spaces(row.get("NUMNORMA", ""))
    year = clean_spaces(row.get("ANONORMA", ""))
    if not num or not year:
        return None

    folded, index_map = fold_with_map(text)
    if not index_map:
        return None

    type_re = type_pattern(row.get("TIPONORMA", ""))
    origins = origin_tokens(row.get("ORIGEM", ""))
    origin_re = ""
    if origins:
        origin_re = rf"(?:\s*[- ]\s*(?:{'|'.join(re.escape(item) for item in origins)}))?"

    pattern = re.compile(
        rf"\b{type_re}{origin_re}\b.{{0,45}}\bN\s*O?\.?\s*{re.escape(num)}"
        rf"\s*(?:/|,?\s*DE\b|,).{{0,60}}\b{re.escape(year)}\b"
    )
    match = pattern.search(folded)
    if match:
        return index_map[match.start()]

    title = fold_text(row.get("TITULO", ""))
    title_tokens = re.findall(r"[A-Z0-9]+", title)
    if len(title_tokens) >= 3:
        loose_title = re.compile(r".{0,20}".join(re.escape(token) for token in title_tokens[:5]))
        match = loose_title.search(folded)
        if match:
            return index_map[match.start()]
    return None


def isolate_act_blocks(blocks: List[str], row: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """Trim prefix material when a row appears to contain a full bulletin."""

    if not blocks:
        return blocks, {"isolated": False, "possible_bulletin": False}

    joined = "\n".join(blocks)
    possible_bulletin = is_possible_bulletin(joined)
    if not possible_bulletin:
        return blocks, {"isolated": False, "possible_bulletin": False}

    start = find_target_heading_start(joined, row)
    if start is None or start <= 0:
        return blocks, {"isolated": False, "possible_bulletin": possible_bulletin}

    trimmed = joined[start:]
    trimmed_blocks = [clean_spaces(line) for line in trimmed.split("\n") if clean_spaces(line)]
    candidate_blocks: List[str] = []
    for block in trimmed_blocks:
        candidate_blocks.extend(split_collapsed_article_block(block))
    if has_article(blocks) and not has_article(candidate_blocks):
        return blocks, {
            "isolated": False,
            "possible_bulletin": possible_bulletin,
            "isolation_rejected": True,
            "candidate_trimmed_prefix_chars": start,
        }
    return trimmed_blocks, {
        "isolated": True,
        "possible_bulletin": possible_bulletin,
        "trimmed_prefix_chars": start,
    }


def is_possible_bulletin(text: str) -> bool:
    folded = fold_text(text)
    if "CODMATERIA=" in folded:
        return True
    if "BOLETIM DO TRIBUNAL DE CONTAS DA UNIAO" in folded:
        return True
    if re.search(r"\bBTCU\s+ADMINISTRATIVO\s*\|\s*ANO\b", folded):
        return True
    return False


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
    """Split a block like 'resolve: Art. 1... Art. 2...' conservatively."""

    block = clean_spaces(block)
    if not block:
        return []
    resolve = re.search(r"\bresolve\s*:", block, re.IGNORECASE)
    if resolve is None:
        return [block]

    first_article = ARTICLE_INLINE_PATTERN.search(block, resolve.end())
    if first_article is None:
        return [block]

    starts = [match.start() for match in ARTICLE_INLINE_PATTERN.finditer(block[first_article.start() :])]
    starts = [first_article.start() + start for start in starts]
    if not starts:
        return [block]

    parts: List[str] = []
    prefix = clean_spaces(block[: starts[0]])
    if prefix:
        parts.append(prefix)
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(block)
        parts.append(clean_spaces(block[start:end]))
    return [part for part in parts if part]


def has_article(blocks: Iterable[str]) -> bool:
    return any(is_article_block(block) for block in blocks)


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


def parse_document(row: Dict[str, Any]) -> DocumentTree:
    """Parse one docs.csv row into a DocumentTree."""

    metadata = row_metadata(row)
    root = LegalNode("root", label=clean_spaces(row.get("TITULO", "")), metadata=metadata)
    for piece in title_text(row):
        root.add_text(piece)

    raw_html = row.get("TEXTONORMA", "") or ""
    blocks = html_fragment_to_blocks(raw_html)
    blocks, isolation = isolate_act_blocks(blocks, row)
    blocks, collapsed_splits = split_collapsed_article_blocks(blocks)
    article_blocks = [block for block in blocks if is_article_block(block)]

    parser_stats: Dict[str, Any] = {
        "structured": bool(article_blocks),
        "article_count": len(article_blocks),
        "block_count": len(blocks),
        "collapsed_splits": collapsed_splits,
        **isolation,
    }

    if not article_blocks:
        for block in blocks:
            root.add_text(block)
        tree = DocumentTree(row.get("KEY", ""), root, metadata, parser_stats)
        assign_node_ids(tree)
        return tree

    stack: List[LegalNode] = [root]
    current: LegalNode = root
    started_normative_text = False
    for block in blocks:
        marker = parse_marker(block)
        if not started_normative_text:
            if marker is None:
                continue
        
            started_normative_text = True
        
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

    tree = DocumentTree(row.get("KEY", ""), root, metadata, parser_stats)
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


def iter_document_trees(csv_path: str | Path) -> Iterator[DocumentTree]:
    csv.field_size_limit(CSV_FIELD_LIMIT)
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            yield parse_document(row)


def iter_rows(csv_path: str | Path) -> Iterator[Dict[str, Any]]:
    csv.field_size_limit(CSV_FIELD_LIMIT)
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def node_path_labels(tree: DocumentTree, node: LegalNode) -> List[str]:
    return [item.label or item.node_type for item in tree.path(node)]


def node_path_types(tree: DocumentTree, node: LegalNode) -> List[str]:
    return [item.node_type for item in tree.path(node)]


def chunk_text_join(parts: Iterable[str]) -> str:
    return "\n".join(part for part in (clean_spaces(item) for item in parts) if part)


def document_chunk_id(tree: DocumentTree) -> str:
    return f"{tree.doc_key}::document::root"


def main_text_chunk_id(tree: DocumentTree) -> str:
    return f"{tree.doc_key}::document_component::main_text"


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
    return chunk_text_join(tree.own_text(node) for node in article_context_nodes(tree, article))


def context_for_grouping(tree: DocumentTree, node: LegalNode) -> str:
    context_nodes = [
        item
        for item in tree.ancestors(node)
        if item.node_type == "root" or item.node_type in GROUPING_NODE_TYPES
    ]
    return chunk_text_join(tree.own_text(item) for item in context_nodes)


def context_for_paragraph(tree: DocumentTree, paragraph: LegalNode) -> str:
    article = nearest_article(paragraph)
    if article is None:
        return context_for_grouping(tree, paragraph)
    #return chunk_text_join([context_for_article(tree, article), tree.own_text(article)])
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
        # Keep the article lead paragraph/caput as the semantic frame for
        # enumerations that branch directly from the caput or from paragraphs.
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
    return chunk_text_join(tree.own_text(item) for item in enumeration_context_nodes(tree, node))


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
    #text = chunk_text_join([context_text, content_text])
    formatted_context = format_context_prefix(context_text)
    
    text = (
        f"{formatted_context} {content_text}"
        if formatted_context
        else content_text
    )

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
    """Yield the multi-layer chunks proposed for hierarchical legal retrieval.

    Layers follow the paper's terminology: document, document_component,
    basic_unit_hierarchy, basic_unit, basic_unit_component, and enumeration.
    Enumeration chunks carry the text of their superior elements up to the
    article caput or paragraph, so they are never embedded in isolation.
    """

    wanted = set(layers or DEFAULT_CHUNK_LAYERS)
    root_text = tree.branch_text(tree.root)
    seen_texts: set[str] = set()
    
    def yield_if_new(chunk: Dict[str, Any]) -> Iterator[Dict[str, Any]]:    
        normalized_text = clean_spaces(chunk["text"])
    
        if normalized_text in seen_texts:
            return
    
        seen_texts.add(normalized_text)    
        yield chunk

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
                content_text=root_text,
                path=[tree.root.label or "document", "Texto principal"],
                path_types=["document", "document_component"],
                covered_node_ids=chunk_covered_node_ids(tree, tree.root),
            )
        )

    for node in tree.walk():
        if node.node_type in GROUPING_NODE_TYPES and "basic_unit_hierarchy" in wanted:
            context = context_for_grouping(tree, node)
            yield from yield_if_new(
                make_hierarchical_chunk(
                    tree,
                    chunk_id=node_chunk_id(tree, "basic_unit_hierarchy", node),
                    layer="basic_unit_hierarchy",
                    node_type=node.node_type,
                    node_id=node.node_id,
                    label=node.label,
                    parent_chunk_id=closest_parent_group_or_component_chunk_id(tree, node),
                    context_text=context,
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
                        content_text=enumeration_expansion_text(tree, node),#content_text=tree.own_text(node),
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


def audit_document(row: Dict[str, Any]) -> Dict[str, Any]:
    raw_blocks = html_fragment_to_blocks(row.get("TEXTONORMA", "") or "")
    isolated_blocks, isolation = isolate_act_blocks(raw_blocks, row)
    expanded_blocks, collapsed_splits = split_collapsed_article_blocks(isolated_blocks)
    article_examples = []
    for block in expanded_blocks:
        marker = parse_marker(block)
        if marker is not None and marker.node_type == "article":
            article_examples.append(marker.label + (" " + marker.body[:120] if marker.body else ""))
        if len(article_examples) >= 5:
            break
    return {
        "doc_key": row.get("KEY", ""),
        "tipo_norma": row.get("TIPONORMA", ""),
        "titulo": row.get("TITULO", ""),
        "structured": bool(article_examples),
        "article_count": sum(1 for block in expanded_blocks if is_article_block(block)),
        "article_examples": article_examples,
        "collapsed_splits": collapsed_splits,
        "raw_block_count": len(raw_blocks),
        "block_count": len(expanded_blocks),
        **isolation,
    }


def write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def command_parse(args: argparse.Namespace) -> int:
    count = write_jsonl(args.out, (tree.to_dict() for tree in iter_document_trees(args.csv_path)))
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
        for tree in iter_document_trees(args.csv_path):
            yield from iter_hierarchical_chunks(tree, layers)
            
    count = write_jsonl(args.out, records())
    print(f"Wrote {count} hierarchical chunks to {args.out}")
    return 0


def command_audit_articles(args: argparse.Namespace) -> int:
    structured = 0
    total = 0

    def records() -> Iterator[Dict[str, Any]]:
        nonlocal structured, total
        for row in iter_rows(args.csv_path):
            record = audit_document(row)
            total += 1
            if record["structured"]:
                structured += 1
            yield record

    count = write_jsonl(args.out, records())
    print(f"Wrote {count} audit records to {args.out}")
    print(f"Structured documents: {structured}/{total}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    parse_cmd = subparsers.add_parser("parse", help="Export parsed trees as JSONL.")
    parse_cmd.add_argument("csv_path")
    parse_cmd.add_argument("--out", required=True)
    parse_cmd.set_defaults(func=command_parse)

    chunks_cmd = subparsers.add_parser("chunks", help="Export multi-layer chunks as JSONL.")
    chunks_cmd.add_argument("csv_path")
    chunks_cmd.add_argument("--out", required=True)
    chunks_cmd.add_argument(
        "--layers",
        default=",".join(DEFAULT_CHUNK_LAYERS),
        help="Comma-separated hierarchical layers to export.",
    )
    chunks_cmd.set_defaults(func=command_chunks)

    audit_cmd = subparsers.add_parser(
        "audit-articles", help="Audit article detection for each document."
    )
    audit_cmd.add_argument("csv_path")
    audit_cmd.add_argument("--out", required=True)
    audit_cmd.set_defaults(func=command_audit_articles)
    return parser


def enumeration_expansion_nodes(node: LegalNode) -> List[LegalNode]:
    result = [node]

    for child in node.children:
        if child.node_type in ENUMERATION_NODE_TYPES:
            result.extend(enumeration_expansion_nodes(child))

    return result

def enumeration_expansion_text(
    tree: DocumentTree,
    node: LegalNode,
) -> str:
    return "\n".join(
        tree.own_text(item)
        for item in enumeration_expansion_nodes(node)
    )

def enumeration_expansion_ids(node: LegalNode) -> List[str]:
    return [
        item.node_id
        for item in enumeration_expansion_nodes(node)
    ]

def format_context_prefix(context_text: str) -> str:
    context_text = clean_spaces(context_text)

    if not context_text:
        return ""

    parts = [
        clean_spaces(part)
        for part in context_text.split("\n")
        if clean_spaces(part)
    ]

    return "[ " + " | ".join(parts) + " ]"

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

#target_key = "NORMA-22101"

#for row in iter_rows("docs.csv"):
#    if row["KEY"] == target_key:
#        tree = parse_document(row)

#        chunks = list(
#            iter_hierarchical_chunks(
#                tree,
#                layers=[
#                    "document_component",
#                    "basic_unit_hierarchy",
#                    "basic_unit",
#                    "basic_unit_component",
#                    "enumeration",
#                ],
#            )
#        )

#       write_jsonl("chunks_teste.jsonl", chunks)

#        print(f"{len(chunks)} chunks gerados.")

#        break