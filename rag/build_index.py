# ============================================================
# rag/build_index.py — build the RAG knowledge base (run once)
#
# Reads the bank Product Disclosure Sheets listed in
# knowledge/pds/sources.csv, splits each page into overlapping
# chunks of about 120 words, drops non-English chunks (some PDS
# repeat every page in Malay), applies the documented fixes in
# knowledge/pds/corrections.csv, and saves them with their source
# (provider, product, page) to knowledge/pds_chunks.json.
#
# The chunks file is committed with the app, so Streamlit Cloud
# never needs the PDFs or a rebuild. agents/retriever.py builds
# the TF-IDF search index from it at start-up (a fraction of a second).
#
# Run from the project folder after adding or replacing a PDF:
#   python rag/build_index.py
# ============================================================

import csv, json, os, re, sys
from pypdf import PdfReader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.guardrails import is_non_english   # same rule as the chat (IG4)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDS_DIR = os.path.join(ROOT, "knowledge", "pds")
OUT = os.path.join(ROOT, "knowledge", "pds_chunks.json")
WORDS, OVERLAP = 120, 30

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "’": "'", "‘": "'",
             "“": '"', "”": '"', "–": "-", "—": "-", "•": "-", "": "-"}


def clean(text: str) -> str:
    for a, b in LIGATURES.items():
        text = text.replace(a, b)
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)          # drop symbols the PDFs mangle
    text = re.sub(r"_{3,}", " ", text)                     # blank form lines
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(words, size=WORDS, overlap=OVERLAP):
    if len(words) <= size:
        yield words
        return
    step = size - overlap
    for start in range(0, len(words) - overlap, step):
        yield words[start:start + size]


def main():
    with open(os.path.join(PDS_DIR, "sources.csv"), encoding="utf-8") as f:
        sources = [r for r in csv.DictReader(f) if r["include"].strip().lower() == "yes"]
    corrections = []
    corr_path = os.path.join(PDS_DIR, "corrections.csv")
    if os.path.exists(corr_path):
        with open(corr_path, encoding="utf-8") as f:
            corrections = list(csv.DictReader(f))
    chunks, skipped, applied = [], 0, 0
    for src in sources:
        path = os.path.join(PDS_DIR, src["file"])
        reader = PdfReader(path)
        for page_no, page in enumerate(reader.pages, 1):
            text = clean(page.extract_text() or "")
            # Documented fixes for text the PDF extraction scrambles
            # (knowledge/pds/corrections.csv), e.g. formulas printed as fractions
            for cor in corrections:
                if cor["file"] == src["file"] and cor["find"] in text:
                    text = text.replace(cor["find"], cor["replace"])
                    applied += 1
            words = text.split()
            for piece in chunk_words(words):
                if len(piece) < 15:
                    continue
                if is_non_english(" ".join(piece)):     # Malay translation pages
                    skipped += 1
                    continue
                chunks.append({
                    "id": f"c{len(chunks):04d}",
                    "provider": src["provider"],
                    "product": src["product"],
                    "loan_type": src["loan_type"],
                    "file": src["file"],
                    "page": page_no,
                    "text": " ".join(piece),
                })
        print(f"{src['provider']:20} {src['product'][:45]:45} pages {len(reader.pages)}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"built_from": [s["file"] for s in sources], "chunks": chunks}, f, indent=1)
    print(f"\n{len(chunks)} English chunks from {len(sources)} documents "
          f"({skipped} non-English chunks left out, {applied} corrections applied) "
          f"-> {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
