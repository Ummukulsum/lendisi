# Lendisi — Explainable AI Credit Self-Assessment Tool

Final Year Project prototype (Asia Pacific University). Lendisi lets an applicant check a likely
financing result, see why in plain language, try changes, get model-checked suggestions and ask an
AI advisor. Analysts get model performance, fairness measures and live monitoring.

**Live app:** https://lendisi.streamlit.app/

> Results are indicative only and are not a bank's lending decision. The models were trained on
> non-Malaysian data (Home Credit, Polish company accounts), so a Malaysian bank may decide differently.

## What it does

| Area | Applicant | Analyst |
|---|---|---|
| Products | Personal financing (cash), credit card, car financing, business (MSME) financing | — |
| Result | Plain-language outcome (Eligible / Needs improvement / Not eligible / Cannot be assessed), the checks behind it, advisory repayment assessment | Model Performance tab |
| Explanation | SHAP chart and written summary, What-If simulator | Global SHAP |
| Recourse | Smallest change on factors the applicant controls, each re-scored before it is shown | — |
| AI advisor | LangGraph advisor with guardrails and Product Disclosure Sheet retrieval | Guardrail events in Live Monitoring |
| Fairness | — | Fairlearn DIR and equalized odds difference with 95% intervals; within / outside / inconclusive |
| Audit | — | Every assessment logged without personal details |

## Quick start

### 1. Install dependencies (Python 3.12)
```bash
pip install -r requirements.txt
```
Versions are pinned: the model files were saved with scikit-learn 1.9.0 and XGBoost 3.3.0.

### 2. Configure secrets
Create `.streamlit/secrets.toml` (never commit it):
```toml
GROQ_API_KEY     = "gsk_your_key_here"   # free at https://console.groq.com
ANALYST_PASSCODE = "choose-a-passcode"   # unlocks the analyst portal

# Optional
# GROQ_MODEL            = "openai/gpt-oss-20b"   # default advisor model
# AUDIT_DB_URL          = "postgresql://..."     # Supabase/Postgres; SQLite data/lendisi.db if unset
# LENDISI_MODEL_VERSION = "v2"                   # "v2" (default) or "v1"
# LENDISI_MSME_MODEL    = "v2"                   # overrides the business model only
```
For a fully local advisor, set `USE_OLLAMA = True` in `agents/recourse_agent.py` and pull the model
named there with Ollama.

### 3. Run the app
```bash
streamlit run app.py
```
If the v1 model files are missing, the app shows a demo-mode warning and uses pre-computed example values.

## Models

`model/model_version.py` chooses the model set; **v2 is the default** and v1 is kept working.

| Set | Used for | Files |
|---|---|---|
| v2 approval (cash, card) | Headline approval estimate | `model/v2/approval_v2_{cash,card}_D_*` |
| v2 repayment (D1) | Advisory repayment category only; never changes the headline | `model/v2/repay_v2_D1_*` |
| v2 business | MSME financing | `model/v2/msme_v2_candidate_*` |
| v1 | Car financing repayment check, and the whole app when `LENDISI_MODEL_VERSION=v1` | `model/*.json`, `model/*.pkl` |

The v2 models are **frozen**: `model/predict_v2.py` checks each frozen file's SHA-256 against its
closure record when it loads and refuses to run on a mismatch. Do not edit, retrain or re-save them.
Method, decisions and results: `model/v2/*_report.md` and `*_closure_record.md`.

Headline order for personal products: BNM card rules → 60% debt-service-ratio limit → approval model.

## Data (not in the repo)

| Dataset | Used for | Place at |
|---|---|---|
| Home Credit Default Risk (Kaggle): `application_train.csv`, `previous_application.csv` | Repayment and approval models | `data/` |
| Polish Companies Bankruptcy `3year.arff` (UCI #365) | Business model | see `model/v2/msme_v2_report.md` |

Only needed to retrain or rerun the notebooks; the app runs from the saved model files.
EDA notebooks: `eda/01_repayment_eda.ipynb`, `02_approval_eda.ipynb`, `03_business_eda.ipynb`.

## AI advisor: CAG, guardrails and RAG

- **CAG (Cache-Augmented Generation):** `knowledge/lendisi_core.md` (with `knowledge/lendisi_personal_v2.md`
  swapped in for the personal-product sections under v2) is placed in full in every system prompt by
  `agents/knowledge.py`. Edit the .md files to change what the advisor knows.
- **Guardrails:** rule-based checks before and after the LLM (`agents/guardrails.py`), specified in
  `knowledge/guardrails_spec.md`. A failed answer is retried once, then replaced by a template built from
  the decision. Triggers are logged (rule ID only) in `guardrail_event` and shown in Live Monitoring.
- **RAG (Retrieval-Augmented Generation):** questions about a lender's product retrieve passages from bank
  Product Disclosure Sheets (`knowledge/pds/`) with TF-IDF search (`agents/retriever.py`); answers cite
  them. After adding or replacing a PDF (and listing it in `knowledge/pds/sources.csv`), run
  `python rag/build_index.py`.

## Tests

```bash
python -m pytest -q                    # unit and integration tests (pytest.ini limits it to tests/)
python -m tests.run_v2_ui_check        # v2 result, recourse and analyst screens
python tests/run_guardrail_eval.py     # guardrails, no API calls (add --llm for real Groq answers)
python tests/run_rag_eval.py           # retrieval accuracy
```
Evaluation results are written to `tests/results/`.

## Deploy to Streamlit Community Cloud

1. Push to GitHub (`.gitignore` excludes `secrets.toml`).
2. Create the app at https://share.streamlit.io with `app.py` as the main file.
3. Under Advanced settings choose **Python 3.12**.
4. Add the secrets from step 2 of Quick start in Settings → Secrets.

The free Groq tier limits how many advisor messages can be answered per day.

## Project structure
```
app.py                      ← entry point + session-state router
model/
  model_version.py          ← v1 / v2 switch (default v2)
  predict_v2.py             ← v2 pipeline: frozen-file check, headline order, SHAP, suggestions()
  predict.py                ← v1 pipeline
  predict_car.py, car_policy.py     ← car financing
  predict_msme.py           ← business (MSME) financing
  card_policy.py            ← BNM credit card rules
  outcomes.py               ← outcome labels
  v2/                       ← frozen v2 models, training notebooks, reports, closure records
explainability/
  shap_explainer.py         ← TreeSHAP local + global explanations
  dice_recourse.py          ← DiCE counterfactuals (v1 path only)
fairness/
  fairness_evaluator.py     ← Fairlearn DIR + equalized odds
agents/
  graph.py                  ← LangGraph advisor graph
  intent_agent.py, decision_context.py, recourse_agent.py   ← advisor nodes and LLM call
  guardrails.py, knowledge.py, retriever.py                 ← guardrails, CAG, RAG
  fairness_agent.py         ← fairness monitoring
storage/
  audit_log.py              ← audit tables (Postgres via SQLAlchemy, SQLite fallback)
knowledge/                  ← advisor knowledge, guardrail spec, PDS index
rag/build_index.py          ← rebuilds the PDS index
loan_offers/                ← bank rates and card offers for the offer comparison
ui/
  role_select.py            ← landing: applicant view, analyst portal
  samples.py                ← "Try a sample profile"
  applicant_form.py, car_view.py, msme_view.py   ← input forms
  result_view.py, shap_plain.py, outcome.py      ← result, What-If, explanations
  recourse_view.py          ← suggestions
  chat_view.py              ← AI advisor
  analyst_view.py, analyst_products.py           ← analyst dashboard
  theme.py, steps.py, transitions.py, architecture.py
tests/                      ← pytest tests and evaluation scripts
eda/                        ← EDA notebooks and figures
```

## Author

Ummu Kulsum Mahmud (TP080621), B.Sc. (Hons) Computer Science Specialism in Artificial Intelligence,
Asia Pacific University of Technology & Innovation.
Supervisor: Ts. Dr. Law Foong Li · Second Marker: Assoc. Prof. Ts. Dr. Vinothini A/P Kasinathan
