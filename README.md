# CreditLens — Explainable AI Credit Scoring Prototype

Research prototype for an FYP demonstrating XAI credit scoring.

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure secrets
Edit `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY   = "gsk_your_key_here"   # free at https://console.groq.com
DEPLOYMENT_ENV = "local"               # "local" = Ollama, "cloud" = Groq
```

### 3. Get the dataset
Download `application_train.csv` from:
https://www.kaggle.com/c/home-credit-default-risk
Place it in `data/application_train.csv`

### 4. Train the model (run once, in Colab or locally)
```bash
python model/train_model.py
```
Saves `xgb_model.pkl`, `preprocessor.pkl`, and test set files to `model/`.

### 5. Run the app
```bash
streamlit run app.py
```

## Demo mode (no model files needed)
The app runs in demo mode with pre-computed values if model `.pkl` files
are not present. All screens are functional.

## Deploy to Streamlit Community Cloud
1. Push to GitHub (`.gitignore` already excludes secrets and .pkl files)
2. Connect repo at https://share.streamlit.io
3. Add `GROQ_API_KEY` and `DEPLOYMENT_ENV = "cloud"` in Settings → Secrets
4. Set `app.py` as the main file

## AI advisor: CAG and guardrails

- **CAG (Cache-Augmented Generation):** `knowledge/lendisi_core.md` holds the
  facts the advisor always needs (the three checks, inputs, fairness results,
  limitations). It is placed in full in every system prompt by
  `agents/knowledge.py`. Edit the .md to change what the advisor knows.
- **Guardrails:** rule-based checks before and after the LLM
  (`agents/guardrails.py`), specified in `knowledge/guardrails_spec.md`.
  A failed answer is retried once, then replaced by a template built from the
  decision. Triggers are logged (rule ID only) in the `guardrail_event` table
  and shown in the analyst Live monitoring tab.
- **RAG (Retrieval-Augmented Generation):** questions about a lender's
  product (fees, early settlement, eligibility) retrieve passages from 9 bank
  Product Disclosure Sheets (`knowledge/pds/`) with TF-IDF search
  (`agents/retriever.py`). The answer cites them and the chat lists the
  sources. After adding or replacing a PDF (and listing it in
  `knowledge/pds/sources.csv`), run `python rag/build_index.py`.
- **Evaluate:** `python tests/run_guardrail_eval.py` (no API calls) or add
  `--llm` to test real Groq answers; `python tests/run_rag_eval.py` for
  retrieval accuracy. Results go to `tests/results/`.

## Architecture
```
app.py                      ← entry point + session-state router
model/
  train_model.py            ← run once to produce .pkl files
  predict.py                ← inference pipeline
explainability/
  shap_explainer.py         ← TreeSHAP local + global explanations
  dice_recourse.py          ← DiCE counterfactual generation
fairness/
  fairness_evaluator.py     ← Fairlearn DIR + Equalised Odds
agents/
  graph.py                  ← LangGraph graph definition
  fairness_agent.py         ← fairness monitoring node
  recourse_agent.py         ← LLM conversational node (gpt-oss-20b via Groq)
ui/
  role_select.py            ← Screen 1: role selector
  applicant_form.py         ← Screen 2: input form
  result_view.py            ← Screen 3: result + SHAP
  recourse_view.py          ← Screen 4: counterfactual options
  chat_view.py              ← Screen 5: AI advisor chat
  analyst_view.py           ← Screen 6: analyst dashboard
```
