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
# v2 (the default): sections 2-7 come from this file instead (model/model_version.py)
V2_PATH = os.path.join(HERE, "..", "knowledge", "lendisi_personal_v2.md")

# v2 wording for the credit-card section of lendisi_core.md
_V2_CARD_SUBS = (
    ("Credit cards use the same three checks as personal financing (approval\n"
     "model, repayment model, DSR up to 60%) plus a fourth: Bank Negara Malaysia's\n"
     "credit card rules (18 March 2011). All four must pass.",
     "Credit cards are checked in this order: Bank Negara Malaysia's credit card\n"
     "rules (18 March 2011), the DSR limit (60%), then the card approval model.\n"
     "The repayment assessment is advice only, as for personal financing."),
    ("That one figure is used for the DSR, both models and the paths.",
     "That one figure is used for the DSR, the repayment assessment and the paths."),
    ("- Both models are told the product is revolving credit (card), not a cash\n  loan.",
     "- The card has its own approval model; the repayment model is told the\n  product is revolving credit."),
    ("- **Paths for a card:** a lower limit, clearing other debts, higher income,\n"
     "  or closing a card with another bank first.",
     "- **Paths for a card:** a lower limit, clearing other debts, or closing a\n"
     "  card with another bank first."),
    ("after an approval, Lendisi lists", "after an Eligible result, Lendisi lists"),
)

_NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


def _is_v2() -> bool:
    try:
        from model.model_version import is_v2
        return is_v2()
    except Exception:
        return False


def _mtime() -> tuple:
    out = []
    for path in (CORE_PATH, V2_PATH):
        try:
            out.append(os.path.getmtime(path))
        except OSError:
            out.append(0.0)
    return (*out, _is_v2())


def _swap_v2(text: str) -> str:
    """Replace sections 2-7 (up to '## 8. Bank offers') with the v2 file."""
    try:
        with open(V2_PATH, encoding="utf-8") as f:
            v2 = f.read()
    except OSError:
        return text
    start, end = text.find("## 2. "), text.find("## 8. Bank offers")
    if start < 0 or end < start:
        return text
    text = text[:start] + v2.strip() + "\n\n" + text[end:]
    for old, new in _V2_CARD_SUBS:
        text = text.replace(old, new)
    return text


@functools.lru_cache(maxsize=4)
def _load(mtime: tuple) -> str:
    try:
        with open(CORE_PATH, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return ""
    if mtime[-1]:
        text = _swap_v2(text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)      # author notes
    text = re.sub(r"\s*\[CONFIRM[^\]]*\]", "", text)          # review markers
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_core_knowledge() -> str:
    """The CAG text placed in every system prompt."""
    return _load(_mtime())


@functools.lru_cache(maxsize=4)
def _numbers(mtime: tuple) -> tuple:
    return tuple(float(n.replace(",", "")) for n in _NUMBER_RE.findall(_load(mtime)))


def core_numbers() -> List[float]:
    """Every number written in the knowledge file (OG2 allow-list)."""
    return list(_numbers(_mtime()))


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token)."""
    return len(text) // 4
