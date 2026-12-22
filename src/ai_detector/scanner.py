#!/usr/bin/env python3
"""Deterministic scanner for AI-generated writing patterns and document forensics."""

from __future__ import annotations

import argparse
import ast
import io
import tokenize
import codecs
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
import xml.etree.ElementTree as ET
from html.parser import HTMLParser


RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"
MAX_INPUT_BYTES = 50_000_000
MAX_ARCHIVE_BYTES = 100_000_000
MAX_MEMBER_BYTES = 20_000_000
MAX_TEXT_CHARS = 2_000_000
EXPECTED_DICTIONARIES = {"kobak_excess_words.csv", "antislop_core.json", "antislop_full.json", "slop_words_2025.json", "slop_phrases_2025.json", "slop_score_words.json", "slop_score_bigrams.json", "slop_score_trigrams.json"}

CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go",
    ".rs", ".c", ".cpp", ".cc", ".h", ".hpp", ".cs", ".rb", ".php",
}

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so",
    "some", "such", "than", "that", "that's", "the", "their", "theirs", "them",
    "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're",
    "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with",
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've",
    "your", "yours", "yourself", "yourselves",
    # Common everyday non-slop verbs/prepositions that appear in broad statistical lists
    "across", "after", "around", "back", "came", "come", "even", "find", "first",
    "found", "get", "give", "goes", "going", "good", "great", "help", "high",
    "just", "keep", "know", "last", "left", "life", "light", "like", "line",
    "little", "long", "look", "made", "make", "many", "might", "much", "must",
    "need", "never", "next", "now", "old", "one", "open", "part", "people",
    "place", "point", "put", "right", "said", "same", "say", "see", "seem",
    "set", "show", "side", "since", "small", "something", "state", "still",
    "take", "tell", "than", "thing", "think", "three", "time", "told", "took",
    "turn", "two", "use", "used", "using", "want", "way", "well", "went",
    "work", "working", "world", "year", "years",
}

EXCESS_VOCAB: dict[str, tuple[str, ...]] = {
    "verbs": (
        "delve", "delves", "delving", "delved",
        "underscore", "underscores", "underscoring", "underscored",
        "showcase", "showcases", "showcasing", "showcased",
        "highlight", "highlights", "highlighting",
        "foster", "fosters", "fostering", "fostered",
        "leverage", "leverages", "leveraging", "leveraged",
        "navigate", "navigates", "navigating",
        "streamline", "streamlines", "streamlining",
        "garner", "garners", "garnering", "garnered",
        "embark", "embarks", "embarking",
        "elevate", "elevates", "elevating",
        "harness", "harnesses", "harnessing",
        "spearhead", "spearheads", "spearheading",
        "illuminate", "illuminates", "illuminating",
        "unveil", "unveils", "unveiling",
        "resonate", "resonates", "resonating",
        "epitomize", "epitomizes", "epitomizing",
        "bolster", "bolsters", "bolstering",
        "revolutionize", "revolutionizes", "revolutionizing",
        "reimagine", "reimagines", "reimagining",
        "unpack", "unpacks", "unpacking",
    ),
    "adjectives": (
        "crucial", "pivotal", "intricate", "meticulous", "comprehensive",
        "multifaceted", "robust", "holistic", "seamless", "dynamic",
        "vibrant", "paramount", "groundbreaking", "transformative",
        "commendable", "nuanced", "notable", "game-changing",
        "state-of-the-art", "enduring", "indelible", "cutting-edge",
        "ever-evolving", "fast-paced",
    ),
    "nouns": (
        "tapestry", "realm", "landscape", "beacon", "testament",
        "cornerstone", "framework", "paradigm", "synergy", "symbiosis",
        "mosaic", "intricacies", "interplay", "myriad", "plethora",
        "hallmark", "trajectory", "ethos", "catalyst",
    ),
    "transitions": (
        "moreover", "furthermore", "additionally", "consequently",
        "subsequently", "ultimately", "notably", "crucially",
        "fundamentally", "remarkably", "meticulously", "seamlessly",
        "in conclusion", "all in all", "at its core",
    ),
}

RHETORIC_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "negative_parallelism",
        "Negative parallelism ('not just X, but Y' / 'not only ... but also')",
        re.compile(
            r"\bnot[ \t]+(?:just|only|merely)\b[^.!?\n\f]{1,90}\b(?:but|rather)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "superficial_ing",
        "'-ing' participial commentary",
        re.compile(
            r",\s+(?:highlighting|underscoring|illustrating|fostering|ensuring|reflecting|showcasing|demonstrating|signaling)\b[^.!?\n]{0,80}",
            re.IGNORECASE,
        ),
    ),
    (
        "copula_avoidance",
        "Copula avoidance ('serves as', 'stands as', 'boasts a', etc.)",
        re.compile(
            r"\b(?:serves as|stands as|functions as|acts as|boasts an?|features an?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "false_range",
        "Range construction ('from X to Y')",
        re.compile(
            r"\bfrom\s+[a-z][a-z \t-]{2,28}\s+to\s+[a-z][a-z \t-]{2,28}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "formulaic_framing",
        "Formulaic opener or closer",
        re.compile(
            r"(?:\bin today's (?:rapidly evolving|fast-paced|digital|modern)\b|\bin a world where\b|\blet's (?:dive in|unpack this)\b|\bchallenges and future\b|\bwill undoubtedly remain\b|\bin conclusion\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "sycophantic_hedging",
        "Hedging / boilerplate importance phrasing",
        re.compile(
            r"(?:\bit is (?:important|crucial|worth|essential) to note\b|\bplays a (?:pivotal|crucial|vital|key) role\b|\bin many ways\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "vague_attribution",
        "Attribution to check in context",
        re.compile(
            r"\b(?:experts|observers|critics|analysts|scholars)\s+(?:argue|note|point out|suggest|emphasize)\b|\bindustry reports\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rhetorical_qa",
        "Rhetorical question + immediate self-answer",
        re.compile(
            r"\?\s+(?:It means|This means|The answer is|Simply put|Because)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rule_of_three",
        "Rule-of-three triad list",
        re.compile(
            r"\b[a-z]{4,},\s+[a-z]{4,},\s+and\s+[a-z]{4,}\b",
            re.IGNORECASE,
        ),
    ),
]

CREATIVE_CLICHES = re.compile(
    r"(?:\bneon-(?:lit|drenched)\b|\bbarely above a whisper\b|\bwhispers? of\b|\bshiver down (?:my|his|her|their) spine\b|\bpang in (?:my|his|her|their) chest\b|\bheart racing against\b|\bon the verge of a (?:major )?breakthrough\b)",
    re.IGNORECASE,
)

CHATBOT_LEFTOVERS = re.compile(
    r"(?:^[ \t]*(?:Certainly!|Great question!|Sure,|Of course!)|I hope this helps!?|\bAs an AI(?: language model)?\b|\bAs a large language model\b|Here is the [^\n]{1,50} you requested)",
    re.IGNORECASE | re.MULTILINE,
)

HIDDEN_UNICODE: dict[str, str] = {
    "\u202f": "U+202F (Narrow No-Break Space)",
    "\u200b": "U+200B (Zero-Width Space)",
    "\u200c": "U+200C (Zero-Width Non-Joiner)",
    "\u200d": "U+200D (Zero-Width Joiner)",
    "\u00a0": "U+00A0 (Non-Breaking Space)",
    "\ufeff": "U+FEFF (Byte Order Mark / ZWNBSP)",
}

DOCUMENT_TOOLS = (
    "reportlab", "pyfpdf", "skia/pdf", "openai", "langchain", "wkhtmltopdf"
)

WORD_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


@dataclass
class PatternHit:
    category: str
    label: str
    count: int
    examples: list[str] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class ExternalDictionaries:
    loaded: bool = False
    dataset_counts: dict[str, int] = field(default_factory=dict)
    total_raw_entries: int = 0
    total_unique_indexed: int = 0
    kobak_style_words: set[str] = field(default_factory=set)
    antislop_core_unigrams: dict[str, float] = field(default_factory=dict)
    antislop_core_phrases: dict[tuple[str, ...], float] = field(default_factory=dict)
    antislop_full_unigrams: dict[str, float] = field(default_factory=dict)
    antislop_full_phrases: dict[tuple[str, ...], float] = field(default_factory=dict)
    slop_words_2025: dict[str, float] = field(default_factory=dict)
    slop_phrases_2025: dict[tuple[str, ...], float] = field(default_factory=dict)
    slop_score_words: set[str] = field(default_factory=set)
    slop_score_bigrams: set[tuple[str, str]] = field(default_factory=set)
    slop_score_trigrams: set[tuple[str, str, str]] = field(default_factory=set)
    max_phrase_len: int = 8
    notes: list[str] = field(default_factory=list)


def _norm_tokens(text: str) -> list[str]:
    return WORD_TOKEN_RE.findall(text.lower())


def _is_valid_unigram(tok: str) -> bool:
    return len(tok) >= 4 and tok not in STOPWORDS


def load_external_dictionaries(resources_dir: Path = RESOURCES_DIR) -> ExternalDictionaries:
    """Load and index all open-source statistical AI writing dictionaries in O(entries)."""
    dicts = ExternalDictionaries()
    if not resources_dir.is_dir():
        dicts.notes.append(f"External resources directory not found at {resources_dir}; using built-in rules only.")
        return dicts

    missing = sorted(name for name in EXPECTED_DICTIONARIES if not (resources_dir / name).is_file())
    if missing:
        dicts.notes.append("Missing dictionaries; results are incomplete: " + ", ".join(missing))

    unique_keys: set[str] = set()

    # 1. Kobak et al. excess words (filter to type == "style")
    kobak_path = resources_dir / "kobak_excess_words.csv"
    if kobak_path.is_file():
        with kobak_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            rows = list(csv.DictReader(f))
        dicts.dataset_counts["kobak_excess_words_total"] = len(rows)
        dicts.total_raw_entries += len(rows)
        for row in rows:
            if row.get("type", "").strip().lower() == "style":
                toks = _norm_tokens(row.get("word", ""))
                if len(toks) == 1 and _is_valid_unigram(toks[0]):
                    dicts.kobak_style_words.add(toks[0])
                    unique_keys.add(toks[0])
        dicts.dataset_counts["kobak_style_indexed"] = len(dicts.kobak_style_words)

    # 2. Antislop core & full weighted lexicons
    for fname, key_name, uni_target, phr_target in (
        ("antislop_core.json", "antislop_core", dicts.antislop_core_unigrams, dicts.antislop_core_phrases),
        ("antislop_full.json", "antislop_full", dicts.antislop_full_unigrams, dicts.antislop_full_phrases),
    ):
        fpath = resources_dir / fname
        if not fpath.is_file():
            continue
        entries = json.loads(fpath.read_text(encoding="utf-8"))
        dicts.dataset_counts[key_name] = len(entries)
        dicts.total_raw_entries += len(entries)
        for item in entries:
            if not isinstance(item, list) or len(item) < 2:
                continue
            toks = _norm_tokens(str(item[0]))
            if not toks:
                continue
            weight = max(0.0, 1.0 - float(item[1]))
            if len(toks) == 1:
                if _is_valid_unigram(toks[0]):
                    uni_target[toks[0]] = max(uni_target.get(toks[0], 0.0), weight)
                    unique_keys.add(toks[0])
            elif 2 <= len(toks) <= dicts.max_phrase_len:
                key = tuple(toks)
                phr_target[key] = max(phr_target.get(key, 0.0), weight)
                unique_keys.add(" ".join(key))

    # 3. 2025 ranked slop words & phrases
    sw_path = resources_dir / "slop_words_2025.json"
    if sw_path.is_file():
        entries = json.loads(sw_path.read_text(encoding="utf-8"))
        dicts.dataset_counts["slop_words_2025"] = len(entries)
        dicts.total_raw_entries += len(entries)
        max_freq = max((float(x[1]) for x in entries if len(x) >= 2), default=1.0)
        for item in entries:
            toks = _norm_tokens(str(item[0]))
            if len(toks) == 1 and _is_valid_unigram(toks[0]):
                norm_score = math.log1p(float(item[1])) / math.log1p(max_freq)
                dicts.slop_words_2025[toks[0]] = max(dicts.slop_words_2025.get(toks[0], 0.0), norm_score)
                unique_keys.add(toks[0])

    sp_path = resources_dir / "slop_phrases_2025.json"
    if sp_path.is_file():
        entries = json.loads(sp_path.read_text(encoding="utf-8"))
        dicts.dataset_counts["slop_phrases_2025"] = len(entries)
        dicts.total_raw_entries += len(entries)
        max_freq = max((float(x[1]) for x in entries if len(x) >= 2), default=1.0)
        for item in entries:
            toks = _norm_tokens(str(item[0]))
            if 2 <= len(toks) <= dicts.max_phrase_len:
                key = tuple(toks)
                norm_score = math.log1p(float(item[1])) / math.log1p(max_freq)
                dicts.slop_phrases_2025[key] = max(dicts.slop_phrases_2025.get(key, 0.0), norm_score)
                unique_keys.add(" ".join(key))

    # 4. EQ-Bench slop-score words, bigrams, trigrams
    for fname, key_name, expected_len, target_set in (
        ("slop_score_words.json", "slop_score_words", 1, dicts.slop_score_words),
        ("slop_score_bigrams.json", "slop_score_bigrams", 2, dicts.slop_score_bigrams),
        ("slop_score_trigrams.json", "slop_score_trigrams", 3, dicts.slop_score_trigrams),
    ):
        fpath = resources_dir / fname
        if not fpath.is_file():
            continue
        entries = json.loads(fpath.read_text(encoding="utf-8"))
        dicts.dataset_counts[key_name] = len(entries)
        dicts.total_raw_entries += len(entries)
        for item in entries:
            raw = item[0] if isinstance(item, list) and item else str(item)
            toks = _norm_tokens(raw)
            if expected_len == 1 and len(toks) == 1 and _is_valid_unigram(toks[0]):
                target_set.add(toks[0])
                unique_keys.add(toks[0])
            elif expected_len > 1 and len(toks) == expected_len:
                tup = tuple(toks)
                target_set.add(tup)  # type: ignore[arg-type]
                unique_keys.add(" ".join(tup))

    dicts.total_unique_indexed = len(unique_keys)
    dicts.loaded = dicts.total_unique_indexed > 0
    return dicts


def read_text_file(path):
    raw = path.read_bytes()
    encoding = "utf-8-sig"
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encoding = "utf-32"
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    try:
        result = raw.decode(encoding)
    except UnicodeError as exc:
        raise ValueError("Cannot decode text. Convert to UTF-8 or use a Unicode BOM.") from exc
    if "\x00" in result:
        raise ValueError("Binary or ambiguous text. Convert to UTF-8.")
    return result.replace("\r\n", "\n").replace("\r", "\n")


def load_docx(path: Path) -> tuple[str, dict[str, str], list[str]]:
    """Extract paragraph text and core/app metadata from a .docx archive."""
    notes: list[str] = []
    metadata: dict[str, str] = {}
    paragraphs: list[str] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            check_archive_limits(zf)
            names = zf.namelist()
            if "word/document.xml" not in names:
                raise ValueError("DOCX is missing its main document")
            parts = ["word/document.xml"] + sorted(n for n in names if re.fullmatch(r"word/(?:header\d+|footer\d+|footnotes|endnotes|comments)\.xml", n))
            for part in parts:
                root = ET.fromstring(zf.read(part))
                for p in root.iter():
                    if p.tag.endswith("}p"):
                        chunks = [t.text for t in p.iter() if t.tag.endswith("}t") and t.text]
                        if chunks:
                            paragraphs.append("".join(chunks))
            for prop_file in ("docProps/core.xml", "docProps/app.xml"):
                if prop_file in zf.namelist():
                    proot = ET.fromstring(zf.read(prop_file))
                    for elem in proot.iter():
                        tag = elem.tag.split("}")[-1]
                        if tag in {"creator", "lastModifiedBy", "created", "modified", "Application"} and elem.text:
                            metadata[tag] = elem.text.strip()
    except (zipfile.BadZipFile, ET.ParseError) as exc:
        raise ValueError(f"Failed to parse DOCX: {exc}") from exc
    notes.append("DOCX body, headers, footers, notes and comments extracted where present; text boxes, images, layout and other embedded content may be omitted. Comments may be from a different author.")
    return "\n\n".join(paragraphs), metadata, notes


def check_archive_limits(archive: zipfile.ZipFile) -> None:
    infos = archive.infolist()
    if len(infos) > 10000 or sum(i.file_size for i in infos) > MAX_ARCHIVE_BYTES:
        raise ValueError("Archive exceeds extraction limits")
    if any(i.file_size > MAX_MEMBER_BYTES for i in infos):
        raise ValueError("Archive member exceeds extraction limit")


class VisibleHTML(HTMLParser):
    """Extract visible HTML text without scripts, styles, or markup."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "template", "head"}:
            self.hidden += 1
        elif not self.hidden and tag in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "template", "head"} and self.hidden:
            self.hidden -= 1
        elif not self.hidden and tag in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def html_text(text: str) -> str:
    parser = VisibleHTML()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def ocr_image(path: Path, language: str = "eng") -> tuple[str, list[str]]:
    exe = shutil.which("tesseract")
    if not exe:
        return "", ["OCR requires Tesseract; install it and retry."]
    try:
        proc = subprocess.run([exe, str(path), "stdout", "-l", language], capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return "", [f"OCR failed: {exc}"]
    if proc.returncode:
        return "", [f"OCR failed: {proc.stderr.strip()[:300]}"]
    notes = ["Text was extracted with OCR. Verify recognition and reading order."]
    if "Failed loading language" in proc.stderr or "Error opening data file" in proc.stderr:
        notes.append("OCR language data unavailable for part of the requested languages. Verify coverage.")
    return proc.stdout, notes


def load_archive_text(path: Path) -> tuple[str, list[str]]:
    """Extract text from common zipped Office, OpenDocument, and EPUB files."""
    ext = path.suffix.lower()
    parts = []
    with zipfile.ZipFile(path) as archive:
        check_archive_limits(archive)
        names = archive.namelist()
        if ext == ".pptx":
            names = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                           key=lambda n: int(re.search(r"slide(\d+)\.xml", n).group(1)))
            names += sorted((n for n in archive.namelist() if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", n)),
                            key=lambda n: int(re.search(r"notesSlide(\d+)\.xml", n).group(1)))
        elif ext in {".odt", ".ods", ".odp"}:
            names = ["content.xml"]
        else:
            names = [n for n in names if n.lower().endswith((".html", ".htm", ".xhtml"))]
        if not names:
            raise ValueError("No supported text content found in archive")
        for name in names:
            info = archive.getinfo(name)
            if info.file_size > 20_000_000:
                raise ValueError(f"Archive member too large: {name}")
            raw = archive.read(name)
            if ext == ".epub":
                parts.append(html_text(raw.decode("utf-8", errors="replace")))
            else:
                root = ET.fromstring(raw)
                if ext == ".pptx":
                    parts.extend("".join(e.text or "" for e in p.iter() if e.tag.endswith("}t"))
                                 for p in root.iter() if p.tag.endswith("}p"))
                else:
                    parts.extend("".join(e.itertext()) for e in root.iter() if e.tag.endswith("}p"))
    return "\n".join(parts), ["Extracted text only; images, layout and some embedded content are not included. PPTX speaker notes may include placeholder or different-author text."] if ext == ".pptx" else ["Extracted text only; images, layout and some embedded content are not included."]


def load_xlsx(path: Path) -> tuple[str, list[str]]:
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError("XLSX requires openpyxl: install it with pip install openpyxl") from exc
    with zipfile.ZipFile(path) as archive:
        check_archive_limits(archive)
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        parts, cells, size = [], 0, 0
        for sheet in workbook:
            if (sheet.max_row or 0) * (sheet.max_column or 0) > 5_000_000:
                raise ValueError("Spreadsheet range too large. Export relevant cells as CSV.")
            for row in sheet.iter_rows(values_only=True):
                cells += len(row)
                if cells > 5_000_000:
                    raise ValueError("Spreadsheet exceeds cell limit")
                for value in row:
                    if value is not None:
                        piece = str(value)
                        size += len(piece) + 1
                        if size > MAX_TEXT_CHARS + 1:
                            raise ValueError("Spreadsheet exceeds text limit")
                        parts.append(piece)
    finally:
        workbook.close()
    return "\n\n".join(parts), ["Spreadsheet cell values only; formulas without cached values, images and charts may be omitted."]


def load_legacy_office(path: Path) -> tuple[str, list[str]]:
    executable = shutil.which("libreoffice") or shutil.which("soffice")
    if not executable:
        raise ValueError(f"{path.suffix} requires LibreOffice; install it or convert the file to a modern format")
    target = {".doc": "docx", ".xls": "xlsx", ".ppt": "pptx", ".rtf": "docx"}[path.suffix.lower()]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        profile = (Path(tmp) / "profile").as_uri()
        result = subprocess.run([executable, f"-env:UserInstallation={profile}", "--headless", "--convert-to", target,
                                 "--outdir", str(out), str(path.resolve())], capture_output=True, text=True, timeout=120, check=False)
        converted = out / (path.stem + "." + target)
        if result.returncode or not converted.is_file():
            raise ValueError("LibreOffice could not convert the document")
        if target == "docx":
            text, _, notes = load_docx(converted)
        elif target == "xlsx":
            text, notes = load_xlsx(converted)
        else:
            text, notes = load_archive_text(converted)
        return text, ["Converted from a legacy format with LibreOffice; conversion may omit content."] + notes


def load_pdf(path: Path, ocr_language: str = "eng", max_ocr_pages: int = 20) -> tuple[str, dict[str, str], list[str]]:
    """Extract PDF metadata from raw bytes and body text via pdftotext if available."""
    notes: list[str] = []
    metadata: dict[str, str] = {}
    raw = path.read_bytes()
    for field_name in ("Producer", "Creator", "Author", "CreationDate", "ModDate"):
        m = re.search(rf"/{field_name}\s*\(([^)]{{1,200}})\)", raw.decode("latin-1", errors="ignore"))
        if m:
            metadata[field_name] = m.group(1).strip()

    text = ""
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        try:
            proc = subprocess.run(
                [pdftotext, str(path), "-"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                text = proc.stdout
            else:
                notes.append("pdftotext returned non-zero status; body text may be incomplete.")
        except (OSError, subprocess.SubprocessError) as exc:
            notes.append(f"pdftotext execution failed: {exc}")
    else:
        notes.append("pdftotext unavailable. Check OCR coverage.")
    # Poppler separates pages with form feeds. OCR pages without a text layer,
    # including blank-text pages in an otherwise searchable PDF.
    pages_text = text.split("\f")
    if pages_text and not pages_text[-1].strip():
        pages_text.pop()
    if not pages_text:
        count = 1
        if shutil.which("pdfinfo"):
            try:
                info = subprocess.run([shutil.which("pdfinfo"), str(path.resolve())], capture_output=True, text=True, timeout=15, check=False)
                found = re.search(r"^Pages:\s+(\d+)", info.stdout, re.MULTILINE)
                if found:
                    count = min(int(found.group(1)), 10000)
            except (OSError, subprocess.SubprocessError):
                pass
        if count == 1:
            notes.append("Unable to establish PDF page count from extracted text; OCR coverage may be incomplete.")
        pages_text = [""] * count
    empty_pages = [i + 1 for i, page in enumerate(pages_text) if not page.strip()]
    if empty_pages and shutil.which("pdftoppm") and shutil.which("tesseract"):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                for number in empty_pages[:max_ocr_pages]:
                    prefix = str(Path(tmp) / f"page{number}")
                    proc = subprocess.run([shutil.which("pdftoppm"), "-f", str(number), "-l", str(number), "-singlefile", "-scale-to", "2400", "-png", str(path.resolve()), prefix],
                                          capture_output=True, timeout=120, check=False)
                    image = Path(prefix + ".png")
                    if proc.returncode or not image.is_file():
                        notes.append(f"Page {number}: rasterization failed; text may be missing.")
                        continue
                    page_text, page_notes = ocr_image(image, ocr_language)
                    pages_text[number - 1] = page_text.replace("\f", "\n")
                    if page_text.strip():
                        notes.extend(page_notes[1:])
                        notes.append(f"Page {number} used OCR. Verify quotations against the image.")
                    if not page_text.strip():
                        notes.append(f"Page {number}: OCR found no text or failed: {'; '.join(page_notes)}")
                text = "\f".join(pages_text)
                notes.append(f"OCR was attempted on up to {max_ocr_pages} pages without extracted text; verify OCR and reading order. Images on pages with a text layer are not OCRed.")
                if len(empty_pages) > max_ocr_pages:
                    notes.append(f"{len(empty_pages) - max_ocr_pages} additional pages without text were not OCRed.")
        except (OSError, subprocess.SubprocessError) as exc:
            notes.append(f"PDF OCR failed: {exc}")
    elif empty_pages:
        notes.append(f"{len(empty_pages)} PDF pages had no extracted text; OCR requires pdftoppm and Tesseract.")
    if not empty_pages:
        notes.append("PDF text layer extracted; images on pages with text are not OCRed and may contain additional writing.")
    return "\f".join(pages_text), metadata, notes


def load_input(target: str | None, inline_text: str | None, requested_mode: str, ocr_language: str = "eng", max_ocr_pages: int = 20) -> tuple[str, str, dict[str, str], list[str]]:
    """Load input text, resolve mode, and return optional document metadata and notes."""
    if inline_text is not None:
        mode = "prose" if requested_mode == "auto" else requested_mode
        return inline_text, mode, {}, []

    if target is None or target == "-":
        if sys.stdin.isatty() and target is None:
            raise ValueError("Provide a file path, --text, or pipe text via stdin.")
        mode = "prose" if requested_mode == "auto" else requested_mode
        data = sys.stdin.read(MAX_TEXT_CHARS + 1)
        if len(data) > MAX_TEXT_CHARS:
            raise ValueError("Input text exceeds the 2 million character limit")
        return data, mode, {}, []

    path = Path(target).absolute()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {target}")
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("Input file exceeds the 50 MB limit")

    ext = path.suffix.lower()
    mode = requested_mode
    if mode == "auto":
        mode = "code" if ext in CODE_EXTENSIONS else "prose"

    if ext == ".docx":
        text, meta, notes = load_docx(path)
        return text, mode, meta, notes
    if ext == ".pdf":
        text, meta, notes = load_pdf(path, ocr_language, max_ocr_pages)
        return text, mode, meta, notes
    if ext in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}:
        text, notes = ocr_image(path, ocr_language)
        return text, mode, {}, notes
    if ext in {".html", ".htm", ".xhtml"}:
        return html_text(read_text_file(path)), mode, {}, ["Extracted visible HTML text; CSS-driven visibility and dynamically rendered content are not evaluated."]
    if ext in {".pptx", ".odt", ".ods", ".odp", ".epub"}:
        text, notes = load_archive_text(path)
        return text, mode, {}, notes
    if ext == ".xlsx":
        text, notes = load_xlsx(path)
        return text, mode, {}, notes
    if ext in {".doc", ".xls", ".ppt", ".rtf"}:
        text, notes = load_legacy_office(path)
        return text, mode, {}, notes
    text_extensions = CODE_EXTENSIONS | {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".rst", ".log", ".tex", ".xml"}
    if ext not in text_extensions:
        raise ValueError(f"Unsupported format {ext or '(no extension)'}; convert to a supported format or pass extracted text via stdin.")
    return read_text_file(path), mode, {}, []


def compute_geometry(text: str) -> dict[str, float | int]:
    """Calculate word counts, sentence burstiness (CV), paragraph uniformity, and TTR."""
    text = re.sub(r"[\u064b-\u065f\u0670]", "", text)
    words = re.findall(r"\b[\w'’-]+\b", text)
    word_count = len(words)
    ttr = round(len({w.lower() for w in words}) / word_count, 3) if word_count else 0.0

    cleaned = re.sub(r"^[ \t]*(?:[-*•]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?۔؟])\s+|\n{2,}", cleaned) if s.strip()]
    sent_lengths = [len(re.findall(r"\b[\w'’-]+\b", s)) for s in raw_sentences]
    sent_lengths = [n for n in sent_lengths if n >= 2]

    sent_count = len(sent_lengths)
    if sent_count:
        mean_len = sum(sent_lengths) / sent_count
        variance = sum((n - mean_len) ** 2 for n in sent_lengths) / sent_count
        std_len = math.sqrt(variance)
        burstiness_cv = std_len / mean_len if mean_len > 0 else 0.0
    else:
        mean_len = std_len = burstiness_cv = 0.0

    paras = [p.strip() for p in re.split(r"\n[ \t]*\n", text) if p.strip()]
    para_lengths = [len(re.findall(r"\b[\w'’-]+\b", p)) for p in paras]
    para_lengths = [n for n in para_lengths if n >= 5]
    para_cv = 0.0
    if len(para_lengths) >= 3:
        p_mean = sum(para_lengths) / len(para_lengths)
        p_std = math.sqrt(sum((n - p_mean) ** 2 for n in para_lengths) / len(para_lengths))
        para_cv = p_std / p_mean if p_mean > 0 else 0.0

    return {
        "word_count": word_count,
        "sentence_count": sent_count,
        "mean_sentence_words": round(mean_len, 2),
        "sentence_std_words": round(std_len, 2),
        "burstiness_cv": round(burstiness_cv, 3),
        "paragraph_count": len(para_lengths),
        "paragraph_cv": round(para_cv, 3),
        "type_token_ratio": ttr,
    }


TOKEN = re.compile(r"[\w]+(?:['’][\w]+)*")
BOUNDARY = re.compile(r"\n[ \t]*\n|\f")
CORE = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(
    {term for terms in EXCESS_VOCAB.values() for term in terms}, key=lambda x: (-len(x), x)
))) + r")\b", re.I)


def analyze_external_dicts(text, mode, dicts, max_examples):
    """Index phrase prefixes once. Retain counts and first offsets only for matches."""
    if not dicts.loaded:
        return {}, []
    terms = dicts.slop_score_bigrams | dicts.slop_score_trigrams | set(dicts.slop_phrases_2025)
    prefixes = set()
    for group in (terms, dicts.antislop_core_phrases, dicts.antislop_full_phrases):
        for key in group:
            prefixes.update(key[:i] for i in range(1, len(key)))
    labels = {
        "external_phrases": "Phrase lists",
        "external_kobak": "Academic style list",
        "external_antislop": "Antislop vocabulary and phrases",
        "external_creative": "Creative vocabulary lists",
    }
    counts = {k: Counter() for k in labels}
    first = {}

    def record(group, key, start, end):
        counts[group][key] += 1
        first.setdefault((group, key), (start, end))

    active, previous = [], 0
    for m in TOKEN.finditer(text):
        w = m.group().lower().replace("’", "'")
        start, end = m.span()
        if w in dicts.kobak_style_words:
            record("external_kobak", w, start, end)
        if w in dicts.antislop_core_unigrams or dicts.antislop_full_unigrams.get(w, 0) >= .65:
            record("external_antislop", w, start, end)
        if w in dicts.slop_words_2025 or w in dicts.slop_score_words:
            record("external_creative", w, start, end)
        gap = text[previous:start]
        pending = []
        if active and gap.isspace() and not BOUNDARY.search(gap):
            for prefix, pos in active:
                key = prefix + (w,)
                if key in terms:
                    record("external_phrases", " ".join(key), pos, end)
                if key in dicts.antislop_core_phrases or key in dicts.antislop_full_phrases:
                    record("external_antislop", " ".join(key), pos, end)
                if key in prefixes:
                    pending.append((key, pos))
        if (w,) in prefixes:
            pending.append(((w,), start))
        active, previous = pending, end

    hits = []
    for group, counter in counts.items():
        if counter:
            top = counter.most_common(max_examples)
            hits.append(PatternHit(group, f"{labels[group]} ({len(counter)} distinct)",
                                   sum(counter.values()), [f"{k} ({n})" for k, n in top],
                                   [first[group, k] for k, n in top]))
    return {}, hits


def discourse_rules(profile):
    """Generate reviewer cues. Match limited spelling variants without changing offsets."""
    if profile == "en":
        return
    data = json.loads((RESOURCES_DIR / "discourse.json").read_text(encoding="utf-8"))
    variants = {}
    for group in ("aaj aj", "mein main me mai men", "ke k kay", "yeh ye",
                  "daur dor", "nahi nahin nhi", "hai hy he", "mutabiq mutabik",
                  "akhir aakhir", "ghalat galat"):
        words = group.split()
        variants.update(dict.fromkeys(words, "(?:" + "|".join(words) + ")"))
    for lang in (("ur", "roman-ur") if profile == "mixed" else (profile,)):
        for name, phrases in data[lang].items():
            options = []
            for phrase in phrases:
                options.append(r"[ \t]+".join(variants.get(w, re.escape(w)) for w in phrase.split()))
            yield lang + " / " + name, re.compile(r"(?<!\w)(?:" + "|".join(options) + r")(?!\w)", re.I)


def sentence_pairs(text, limit):
    """Find lexical overlap within a window of three sentences. Keep original spans."""
    recent = []
    examples, spans, total, changed = [], [], 0, 0
    previous = 0
    for m in re.finditer(r"(?:[^.!?۔؟\n\f]|\.(?=\d))+[.!?۔؟]*", text):
        if BOUNDARY.search(text[previous:m.start()]):
            recent.clear()
        previous = m.end()
        if m.end() - m.start() > 1200:
            recent.clear()
            continue
        raw = m.group().strip()
        if not raw:
            continue
        start = m.start() + len(m.group()) - len(m.group().lstrip())
        span = (start, start + len(raw))
        words = TOKEN.findall(raw.casefold())
        terms = {"<number>" if w.isdecimal() else w for w in words}
        if len(words) >= 5 and len(terms) >= 4:
            for old, other in reversed(recent):
                same = len(terms & old)
                if same >= 4 and same * 4 >= 3 * len(terms | old):
                    total += 1
                    left = text[other[0]:other[1]]
                    qualifiers = r"\d+|\b(?:no|not|never|without|may|might|must|will|نہیں|نہ|nahi|nahin|nhi)\b|n['’]t\b"
                    if re.findall(qualifiers, left.casefold()) != re.findall(qualifiers, raw.casefold()):
                        changed += 1
                    if total <= limit:
                        for a, b in (other, span):
                            examples.append(text[a:b][:180])
                            spans.append((a, min(b, a + 180)))
                    break
        recent.append((terms, span))
        recent = recent[-3:]
    if total:
        return PatternHit("sentence_overlap", f"Nearby sentence pairs sharing words ({changed} with different numbers or qualifier matches)",
                          total, examples, spans)


def analyze_prose(text, mode, max_examples, geo, dicts, profile="en"):
    hits = []
    normalized = text.replace("’", "'").replace("‘", "'")

    def collect(category, label, regex, minimum=1):
        spans, examples, count = [], [], 0
        for m in regex.finditer(normalized):
            if BOUNDARY.search(m.group()):
                continue
            count += 1
            if count <= max_examples:
                spans.append(m.span())
                examples.append(text[m.start():m.end()][:180])
        if count >= minimum:
            hits.append(PatternHit(category, label, count, examples, spans))

    # Count repeated sentence starts while retaining only bounded examples.
    starts = re.compile(r"(?:\A[ \t\n]*|(?<=[.!?۔؟])[ \t\n]+|(?<=\n\n)[ \t]*)(\w+(?:[ \t]+\w+){2})")
    counts = Counter()
    for m in starts.finditer(normalized):
        counts[" ".join(m[1].lower().split())] += 1
    repeated = {key for key, n in counts.most_common(5) if n >= 3}
    if repeated:
        spans = {key: [] for key in repeated}
        for m in starts.finditer(normalized):
            key = " ".join(m[1].lower().split())
            if key in repeated and len(spans[key]) < max_examples:
                spans[key].append(m.span(1))
        for key in sorted(repeated, key=lambda k: (-counts[k], k)):
            hits.append(PatternHit("repetition", "Repeated three-word opening", counts[key],
                                   [text[a:b] for a, b in spans[key]], spans[key]))
    pair = sentence_pairs(text, max_examples)
    if pair:
        hits.append(pair)
    english = profile in ("en", "mixed")
    for label, regex in discourse_rules(profile):
        collect("discourse", label, regex)
    for _, label, regex in (RHETORIC_PATTERNS if english else ()):
        collect("rhetoric", label, regex)
    if english:
        collect("formatting", "Conversational response phrasing", CHATBOT_LEFTOVERS)
    collect("formatting", "Bold bullet headings", re.compile(
        r"^[ \t]*(?:[-*•]|\d+\.)[ \t]+\*\*[^*\n]{2,55}(?::\*\*|\*\*:)", re.M))
    collect("formatting", "Title case heading openings", re.compile(
        r"^ {0,3}#{1,6}[ \t]+[A-Z]\w+(?:[ \t]+[A-Z]\w+)+", re.M), 2)
    collect("formatting", "Emoji at line openings", re.compile(
        r"^[ \t]*(?:#{1,6}|[-*•])?[ \t]*[\U0001F300-\U0001FAFF✅⚠]", re.M))
    collect("formatting", "Em dashes", re.compile("—"), 2)
    collect("technical", "ChatGPT referral parameter", re.compile(r"\butm_source=chatgpt\.com\b", re.I))
    for ch, label in HIDDEN_UNICODE.items():
        collect("technical", label, re.compile(ch))
    if english and mode == "creative":
        collect("creative_slop", "Recurring sensory expressions", CREATIVE_CLICHES)
    if geo["word_count"] >= 80:
        if geo["sentence_count"] >= 6 and geo["burstiness_cv"] < .35:
            hits.append(PatternHit("burstiness", "Similar sentence lengths", 1))
        if geo["paragraph_count"] >= 4 and geo["paragraph_cv"] < .20:
            hits.append(PatternHit("burstiness", "Similar paragraph lengths", 1))
    counts, first = Counter(), {}
    for m in (CORE.finditer(normalized) if english else ()):
        key = m.group().lower()
        first.setdefault(key, m.span())
        counts[key] += 1
    if counts:
        top = counts.most_common(max_examples)
        hits.append(PatternHit("vocabulary", "Core vocabulary list", sum(counts.values()),
                               [f"{w} ({n})" for w, n in top], [first[w] for w, n in top]))
    hits.extend(analyze_external_dicts(text, mode, dicts, max_examples)[1])
    return {}, hits


def analyze_code(text: str, max_examples: int, python=True, notes=None) -> tuple[dict[str, float], list[PatternHit]]:
    lines = text.splitlines()
    non_empty = [ln for ln in lines if ln.strip()]
    tree = None
    if python:
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            pass
    if tree is not None:
        comment_lines = [tok.string for tok in tokenize.generate_tokens(io.StringIO(text).readline)
                         if tok.type == tokenize.COMMENT and not tok.line[:tok.start[1]].strip()]
    else:
        if notes is not None:
            notes.append("Python structure skipped. Comment matching is approximate.")
        comment_lines = [ln.strip() for ln in non_empty if ln.strip().startswith(("#", "//", "/*"))]
    verbose_comments = [ln[:180] for ln in comment_lines if re.search(
        r"\b(?:Initialize|Create|Define|Configure|Iterate|Return|Check if|Helper function to)\s+the\b", ln, re.I)]
    generic_ids = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in {"data", "result", "item", "temp", "flag", "manager", "payload"}] if tree else []
    try_blocks = [n for n in ast.walk(tree) if isinstance(n, (ast.Try, getattr(ast, "TryStar", ast.Try)))] if tree else []

    hits: list[PatternHit] = []
    comment_ratio = len(comment_lines) / max(1, len(non_empty))
    if verbose_comments:
        hits.append(PatternHit("code", "Step-by-step comments", len(verbose_comments), verbose_comments[:max_examples]))
    elif comment_ratio > 0.30 and len(non_empty) >= 20:
        hits.append(PatternHit("code", f"High comment-to-code ratio ({comment_ratio:.0%})", len(comment_lines)))

    id_density = (len(generic_ids) / max(1, len(non_empty))) * 100.0
    if len(generic_ids) >= 6 and id_density >= 15.0:
        hits.append(PatternHit("code", f"High generic identifier density ({id_density:.1f}/100 lines)", len(generic_ids)))

    if len(try_blocks) >= 3 and len(non_empty) < 120:
        hits.append(PatternHit("code", "Repeated try/catch blocks", len(try_blocks)))

    for ch, label in HIDDEN_UNICODE.items():
        cnt = text.count(ch)
        if cnt:
            hits.append(PatternHit("technical", f"Unicode {label}", cnt))

    return {}, hits


def analyze_metadata(metadata: dict[str, str]) -> tuple[float, list[PatternHit]]:
    """Inspect extracted DOCX/PDF metadata for automation or timestamp anomalies."""
    hits: list[PatternHit] = []
    if not metadata:
        return 0.0, hits

    for key in ("Producer", "Creator", "Application"):
        val = metadata.get(key, "")
        if any(gen in val.lower() for gen in DOCUMENT_TOOLS):
            hits.append(PatternHit("metadata", f"Document tool in {key}", 1))

    c_date = metadata.get("CreationDate") or metadata.get("created")
    m_date = metadata.get("ModDate") or metadata.get("modified")
    if c_date and m_date and c_date == m_date:
        hits.append(PatternHit("metadata", f"Identical creation and modification timestamp", 1))
    return 0.0, hits


def safe_display(value):
    return "".join(ch if ch.isprintable() and ch not in "<>&\x60" else
                   f"U+{ord(ch):04X}" for ch in str(value))


def format_markdown(report: dict[str, object]) -> str:
    """Render a concise, structured Markdown report."""
    lines = [
        f"## AI Writing Pattern Scan ({report['mode']} mode)",
        f"- **Status:** {report['status']}",
        f"- **Extraction coverage:** {report['extraction_coverage']}",
        "- **Interpretation:** Observations only; these patterns do not establish authorship or an AI-use probability.",
    ]
    geo = report["geometry"]
    lines.append(
        f"- **Text Geometry:** {geo['word_count']} words, {geo['sentence_count']} sentences, "
        f"mean={geo['mean_sentence_words']}w, burstiness CV={geo['burstiness_cv']}, TTR={geo['type_token_ratio']}"
    )
    dstats = report["dictionary_stats"]
    lines.append(
        f"- **Dictionaries Indexed:** {dstats['total_unique_external_patterns']:,} unique external patterns "
        f"({dstats['total_raw_external_entries']:,} raw entries across {dstats['source_files']} files)"
    )
    for note in report["notes"]:
        lines.append(f"- **Note:** {safe_display(note)}")

    if report["metadata"]:
        meta_str = ", ".join(f"{k}={v}" for k, v in report["metadata"].items())
        lines.append(f"- **Document Metadata:** {safe_display(meta_str)}")

    hits = report["hits"]
    if hits:
        lines.append("\n### Observed patterns")
        for h in hits:
            ex = f" — Examples: `{' | '.join(map(safe_display, h['examples']))}`" if h["examples"] else ""
            locations = h.get("locations", [])
            loc = f" — extracted-text lines: {', '.join(str(x['extracted_line']) for x in locations)}" if locations else ""
            if locations and all('pdf_page' in x for x in locations):
                loc += f"; PDF pages: {', '.join(str(x['pdf_page']) for x in locations)}"
            lines.append(f"- **[{h['category']}]** {h['label']} (count={h['count']}){ex}{loc}")
    else:
        lines.append("\n### Observed patterns\n- No patterns detected in the extracted text.")

    return "\n".join(lines)


def location(text, example, start, end, pdf_pages):
    entry = {"example": example, "extracted_line": text.count("\n", 0, start) + 1,
             "extracted_offset": start, "extracted_end": end}
    if pdf_pages:
        entry["pdf_page"] = text.count("\f", 0, start) + 1
    return entry


def extracted_locations(text, examples, pdf_pages=False):
    """Compatibility helper for callers without scanner spans."""
    found, cursors = [], {}
    for example in examples:
        candidate = re.sub(r" \(\d+\)$", "", example).strip()
        if not candidate:
            continue
        rx = re.compile(r"(?<!\w)" + re.escape(candidate) + r"(?!\w)", re.I)
        match = rx.search(text, cursors.get(candidate.lower(), 0))
        if match:
            cursors[candidate.lower()] = match.end()
            found.append(location(text, example, *match.span(), pdf_pages))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan text, documents, or code for AI-writing patterns.")
    parser.add_argument("target", nargs="?", help="Path to file (.txt, .md, .docx, .pdf, code) or '-' for stdin")
    parser.add_argument("--text", help="Inline text to analyze instead of a file")
    parser.add_argument("--mode", choices=("auto", "prose", "academic", "creative", "code"), default="auto")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    parser.add_argument("--max-examples", type=int, default=5, help="Max example snippets per matched pattern")
    parser.add_argument("--no-external-dicts", action="store_true", help="Disable loading 50k+ dictionaries from resources/")
    parser.add_argument("--ocr-language", default="eng", help="Tesseract language code(s), e.g. eng or eng+urd; language data must be installed")
    parser.add_argument("--max-ocr-pages", type=int, default=20, help="Maximum pages without a text layer to OCR in a PDF (1-200; default 20)")
    parser.add_argument("--language", choices=("en", "ur", "roman-ur", "mixed"), default="en",
                        help="Editorial phrase lists independent of OCR language")
    parser.add_argument("--counts-only", action="store_true", help="Omit examples, locations, metadata and metadata observations")
    parser.add_argument("--include-metadata", action="store_true", help="Include raw document properties, possibly including names")
    args = parser.parse_args()
    if args.counts_only:
        args.max_examples = 0
    if args.target is not None and args.text is not None:
        parser.error("Choose one input, either a path/stdin or --text")
    if not 0 <= args.max_examples <= 25:
        parser.error("--max-examples must be between 0 and 25")
    if not re.fullmatch(r"[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*", args.ocr_language):
        parser.error("--ocr-language must be Tesseract language codes separated by +")
    if not 1 <= args.max_ocr_pages <= 200:
        parser.error("--max-ocr-pages must be between 1 and 200")

    try:
        text, mode, metadata, notes = load_input(args.target, args.text, args.mode, args.ocr_language, args.max_ocr_pages)
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError("Extracted text exceeds the 2 million character limit; split the input before scanning")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.no_external_dicts or mode == "code" or args.language in ("ur", "roman-ur"):
        dicts = ExternalDictionaries()
    else:
        try:
            dicts = load_external_dictionaries()
        except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError) as exc:
            print(f"Error loading dictionaries: {exc}. Use --no-external-dicts to scan without them.", file=sys.stderr)
            return 1
        notes.extend(dicts.notes)

    geo = compute_geometry(text)
    letters = sum(ch.isalpha() for ch in text)
    if args.language in ("en", "mixed") and letters and sum(ch.isalpha() and not ch.isascii() for ch in text) / letters > 0.15:
        notes.append("Text contains substantial non-ASCII writing; pattern dictionaries are English-oriented and may miss relevant features. This is not language detection.")
    if not letters:
        geo = compute_geometry("")
    if int(geo["word_count"]) == 0:
        notes.append("Insufficient text: no words were extracted. Provide readable text or OCR the document.")
    elif 0 < int(geo["word_count"]) < 80:
        notes.append("Short sample (under 80 words): statistical burstiness and density signals have low reliability.")

    extension = Path(args.target).suffix.lower() if args.target and args.target != "-" else ""
    if mode == "code":
        _, hits = analyze_code(text, args.max_examples, extension in ("", ".py"), notes)
    else:
        try:
            _, hits = analyze_prose(text, mode, args.max_examples, geo, dicts, args.language)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Error reading language resources: {exc}", file=sys.stderr)
            return 1
        if args.language != "en":
            notes.append("Urdu and Roman Urdu lists are small editorial aids. Verify regional usage and transliteration.")
        if any(h.category == "sentence_overlap" for h in hits):
            notes.append("Overlap counts pairs, with two examples per displayed pair. Compare meaning manually.")
        if dicts.loaded:
            notes.append("Vocabulary lists overlap. Never add category counts. Each term shows its first occurrence.")
    if not args.counts_only:
        hits.extend(analyze_metadata(metadata)[1])
    if not args.include_metadata or args.counts_only:
        metadata = {}
    direct_text = extension in (CODE_EXTENSIONS | {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".rst", ".log", ".tex", ".xml"}) or not extension
    coverage = "direct_text" if direct_text else "partial_or_unknown"
    if direct_text:
        notes.append("Coverage describes the supplied text only; decoding or prior extraction may have omitted content.")
    else:
        notes.append("Extraction coverage is partial or unknown; success does not mean every part of the source was extracted.")
    rendered_hits = []
    for hit in hits:
        item = asdict(hit)
        spans = item.pop("spans")
        item["locations"] = [
            location(text, example, start, end, extension == ".pdf")
            for example, (start, end) in zip(hit.examples, spans)
        ]
        rendered_hits.append(item)
    report = {
        "mode": mode,
        "language_profile": args.language if mode != "code" else None,
        "status": "ok" if int(geo["word_count"]) else "insufficient_text",
        "interpretation": "Observations only; no authorship determination or AI-use probability is provided.",
        "extraction_coverage": coverage,
        "location_scope": "Lines and offsets refer to extracted text; PDF page numbers are supplied where available. Lines and pages start at 1. Character offsets start at 0 and exclude the end. Aggregates may lack locations.",
        "geometry": geo,
        "dictionary_stats": {
            "external_loaded": dicts.loaded,
            "total_raw_external_entries": dicts.total_raw_entries,
            "total_unique_external_patterns": dicts.total_unique_indexed,
            "datasets": dicts.dataset_counts,
            "source_files": sum(key != "kobak_style_indexed" for key in dicts.dataset_counts),
        },
        "metadata": metadata,
        "hits": rendered_hits,
        "notes": notes,
    }

    if not letters:
        report["hits"] = []
    if report["hits"] and all(h["category"].startswith("external_") or h["category"] == "vocabulary"
                              for h in report["hits"]):
        notes.append("Vocabulary matches only. These are ordinary words or phrases. No independent editorial issue identified by the rules.")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_markdown(report))
    return 0 if report["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
