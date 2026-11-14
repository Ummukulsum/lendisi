# ============================================================
# tests/run_rag_eval.py — retrieval quality of the RAG step
#
# For each question in tests/rag_cases.csv (written from the PDS
# documents, with the file that holds the answer):
#   routed  : did the intent router send it to RAG (bank_product)?
#   hit@1   : is the top passage from a correct document?
#   hit@3   : is a correct document in the top 3?
#   MRR     : mean reciprocal rank of the first correct passage
# Run:  python tests/run_rag_eval.py      (no API calls)
# ============================================================
import csv, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agents.intent_agent import classify_intent
from agents.retriever import retrieve

rows, routed, h1, h3, rr = [], 0, 0, 0, 0.0
with open(os.path.join(ROOT, "tests", "rag_cases.csv"), encoding="utf-8") as f:
    cases = list(csv.DictReader(f))
for c in cases:
    expected = set(c["expected_files"].split("|"))
    intent = classify_intent(c["question"])["intent"]
    docs = retrieve(c["question"])
    files = [d["file"] for d in docs]
    rank = next((i + 1 for i, fl in enumerate(files) if fl in expected), None)
    routed += intent == "bank_product"
    h1 += rank == 1
    h3 += rank is not None and rank <= 3
    rr += 1 / rank if rank else 0
    rows.append({"case_id": c["case_id"], "question": c["question"], "intent": intent,
                 "rank_of_correct": rank or "-", "top_source": docs[0]["source"] if docs else "none",
                 "top_score": docs[0]["score"] if docs else 0})
n = len(cases)
print(f"Questions: {n}")
print(f"Routed to RAG (bank_product intent): {routed}/{n}")
print(f"Hit@1: {h1}/{n} ({h1 / n:.0%})   Hit@3: {h3}/{n} ({h3 / n:.0%})   MRR: {rr / n:.2f}")
for r in rows:
    if r["rank_of_correct"] != 1 or r["intent"] != "bank_product":
        print(f"  {r['case_id']} rank {r['rank_of_correct']}, intent {r['intent']}: {r['question'][:60]} -> {r['top_source']}")
os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
with open(os.path.join(ROOT, "tests", "results", "rag_results.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(os.path.join(ROOT, "tests", "results", "rag_summary.json"), "w") as f:
    json.dump({"n": n, "routed": routed, "hit@1": h1, "hit@3": h3, "mrr": round(rr / n, 3)}, f, indent=2)
