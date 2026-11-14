# ============================================================
# agents/knowledge.py — Cache-Augmented Generation (CAG)
#
# PURPOSE
#   Load knowledge/lendisi_core.md once and hand it to the advisor's
#   system prompt on every turn.
#
# CAG vs RAG
#   CAG: a small, stable body of knowledge that is ALWAYS needed (how
#   Lendisi decides, what the inputs mean, fairness results, limits)
#   is placed in the prompt in full. Nothing to search, so it cannot
#   "miss" a fact, and it costs no retrieval time.
#   RAG (later): large or changing documents (bank product sheets,
#   BNM / AKPK material) are searched and only the relevant chunks
#   are added.
#
# CACHING
#   The file is read once per file version (keyed on its modification
#   time), so editing the .md is picked up without a restart.
# ============================================================

import functools
import os
import re
from typing import List

HERE = os.path.dirname(os.path.abspath(__file__))
CORE_PATH = os.path.join(HERE, "..", "knowledge", "lendisi_core.md")

_NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


def _mtime() -> float:
    try:
        return os.path.getmtime(CORE_PATH)
    except OSError:
        return 0.0


@functools.lru_cache(maxsize=2)
def _load(mtime: float) -> str:
    try:
        with open(CORE_PATH, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)      # author notes
    text = re.sub(r"\s*\[CONFIRM[^\]]*\]", "", text)          # review markers
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_core_knowledge() -> str:
    """The CAG text placed in every system prompt."""
    return _load(_mtime())


@functools.lru_cache(maxsize=2)
def _numbers(mtime: float) -> tuple:
    return tuple(float(n.replace(",", "")) for n in _NUMBER_RE.findall(_load(mtime)))


def core_numbers() -> List[float]:
    """Every number written in the knowledge file (OG2 allow-list)."""
    return list(_numbers(_mtime()))


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token)."""
    return len(text) // 4
