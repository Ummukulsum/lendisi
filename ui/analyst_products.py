# ============================================================
# ui/analyst_products.py — analyst dashboard sections for the
# car (hire purchase) check and credit cards
#
#   car_model_section()    Model performance tab: rule table, how the
#                          repayment model is adapted, rules vs model,
#                          what a model-only "Unlikely" would have meant
#   card_section()         Model performance tab: the 5% convention,
#                          BNM card rules, card offers from the PDS sheets
#   car_fairness_section() Fairness tab: age, split into the model layer
#                          (held-out data) and the rule layer (age at end)
#   product helpers        Live monitoring: product labels, car outcome
#                          bands, rule declines, input range flags
#
# Everything here is computed from files already in the repo
# (model/X_test.csv, y_test.csv, tests/results/, loan_offers/), so the
# numbers match the scripts that produced them.
# ============================================================

import os

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.join(ROOT, "model")
RESULTS_DIR = os.path.join(ROOT, "tests", "results")

AGE_BANDS = [(18, 25), (26, 35), (36, 45), (46, 55), (56, 70)]
PRODUCT_LABELS = {"personal": "Personal financing", "credit_line": "Credit card", "car": "Car (hire purchase)",
                  "msme": "Business (MSME)"}
CAR_RULE_NAMES = {
    "deposit": "Deposit below 10%", "eir": "EIR above the legal cap", "tenure": "Tenure too long",
    "car_age": "Car too old at end of loan", "age_end": "Age at end of loan above 70",
    "income": "Net income below RM 2,000", "dsr": "DSR above 70%", "enquiries": "Many credit enquiries (flag)",
    "card_income": "Card: income below RM 24,000 a year", "card_issuers": "Card: too many issuers",
    "card_limit": "Card: limit above 2x monthly income",
}


def product_label(loan_type) -> str:
    if loan_type in PRODUCT_LABELS:
        return PRODUCT_LABELS[loan_type]
    if not loan_type or (isinstance(loan_type, float) and np.isnan(loan_type)):
        return "Personal financing"          # rows logged before loan_type existed
    try:
        from loan_offers.loan_offers import LOAN_TYPES
        return LOAN_TYPES.get(loan_type, {}).get("label", str(loan_type))
    except Exception:
        return str(loan_type)


# ── Held-out data, car-style ───────────────────────────────────
@st.cache_data(show_spinner=False)
def _car_heldout(stamp):
    """P(default) on the 30,000 held-out rows, scored the way the car check
    scores them (instalment ÷ loan fixed at its median), with outcomes."""
    from model import predict as P
    from model.predict_car import reference
    b, ref = P.load_model(), reference()
    X = pd.read_csv(os.path.join(MODEL_DIR, "X_test.csv"))
    y = pd.read_csv(os.path.join(MODEL_DIR, "y_test.csv"))["TARGET"].to_numpy()
    Xc = X[b["all_features"]].copy()
    Xc["ANNUITY_CREDIT_RATIO"] = ref["annuity_median"]
    p = b["model"].predict_proba(b["preprocessor"].transform(Xc))[:, 1]
    return dict(p=p, y=y, age=X["AGE_YEARS"].to_numpy(), thr=ref["threshold"], band_lo=ref["band_lo"])


def _heldout():
    from model import predict as P
    return _car_heldout(P._artefact_stamp())


def _read_text(name):
    path = os.path.join(RESULTS_DIR, name)
    return open(path, encoding="utf-8").read() if os.path.exists(path) else None


# ── Model performance tab ──────────────────────────────────────
def car_model_section():
    st.markdown("##### Car financing (hire purchase) check")
    st.caption("Rules first, then the repayment model. Legal limits make an application impossible "
               "as entered; bank-practice rules make it Unlikely; the model can only move a passing "
               "application to Borderline. Script: model/predict_car.py. Rules: model/car_policy.py")
    try:
        from model.car_policy import CAR_POLICY
        from model.predict_car import reference
        ref = reference()
        h = _heldout()
    except Exception as e:
        st.info(f"Car check could not be loaded: {e}")
        return

    p, y = h["p"], h["y"]
    high = p >= h["thr"]
    border = (p >= h["band_lo"]) & ~high
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model line", f"{h['thr'] * 100:.0f}% risk",
              help="The repayment model's P(default) threshold. At or above it the car check says "
                   "Borderline with the model's reasons, never Unlikely.")
    c2.metric("Borderline band from", f"{h['band_lo'] * 100:.1f}% risk",
              help="85th percentile of held-out applicants below the line: the 15% of passing "
                   "applicants closest to it.")
    c3.metric("Held-out at or above the line", f"{high.mean():.1%}",
              help=f"Share of the {len(p):,} held-out rows, scored the car way.")
    c4.metric("Of those, repaid", f"{1 - y[high].mean():.0%}" if high.any() else "—",
              help="If the model alone could say Unlikely, this share of the people it turned "
                   "away would have repaid. That is why it can only say Borderline.")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Default rate below the band", f"{y[p < h['band_lo']].mean():.1%}")
    c6.metric("Default rate in the Borderline band", f"{y[border].mean():.1%}" if border.any() else "—")
    c7.metric("Default rate at or above the line", f"{y[high].mean():.1%}" if high.any() else "—")
    c8.metric("Held-out rows", f"{len(p):,}")
    st.caption("The held-out rows are Home Credit cash loans and cards, not car loans, scored with "
               "instalment ÷ loan fixed at its median as the car check does. Read the default rates "
               "as how well the model ranks risk, not as car-loan default rates.")

    with st.expander("Rules and where each number comes from"):
        rows = [dict(rule=k.replace("_", " "), value=v["value"], type=v["type"], source=v["source"])
                for k, v in CAR_POLICY.items()]
        st.dataframe(pd.DataFrame(rows).astype({"value": str}), width="stretch", hide_index=True)
        st.caption("Legal: Hire-Purchase Act 1967 as amended (in force 1 June 2026) and BNM. "
                   "Bank practice: typical published criteria; a bank may use other limits.")

    with st.expander("How the repayment model is adapted for car loans"):
        st.markdown(f"""
- **Instalment ÷ loan fixed at the training median ({ref['annuity_median']:.3f}).** Its learned effect is
  jagged and reflects Home Credit's own products, not car-loan risk, so tenure reaches the model only
  through DSR; the tenure rules handle the rest.
- **Credit enquiries are a rule flag, not a model input.** In the data more enquiries *lowered* risk
  (selection bias), so 4 or more in a year gives a Borderline flag instead.
- **Every numeric input is range-checked** against the held-out data (1st–99th percentile and min/max).
  Inputs outside it are flagged on the result and counted in Live monitoring.
- **The approval model is not used for the outcome.** Its score is kept for analysts only (Live
  monitoring, `approval_chance`); it is never shown to the applicant or sent to the advisor.
""")

    txt = _read_text("car_rules_vs_model.txt")
    with st.expander("What the model adds to the rules (80 synthetic profiles)"):
        if txt:
            st.code(txt, language=None)
        else:
            st.caption("Run `python -m tests.car_rules_vs_model` to produce this comparison.")
    txt = _read_text("car_model_checks.txt")
    if txt:
        with st.expander("Model checks for car inputs (tests/car_model_checks.py)"):
            st.code(txt, language=None)


def card_section():
    st.markdown("##### Credit cards")
    st.caption("Same two models as personal financing, with one consistent monthly commitment and "
               "BNM's card rules checked first. Rules: model/card_policy.py")
    try:
        from model.card_policy import CARD_POLICY
    except Exception as e:
        st.info(f"Card rules could not be loaded: {e}")
        return
    st.markdown("""
- **5% of the limit everywhere.** In both Home Credit datasets a revolving line's instalment is exactly
  5% of its limit, and every card PDS sets a 5% minimum payment. The same figure feeds the DSR rule,
  the repayment model (`ANNUITY_CREDIT_RATIO` 0.05, revolving contract), the approval model
  (`INSTAL_INCOME_RATIO`, `IS_REVOLVING` 1, no term) and the recourse search.
- **No repayment term.** The term slider is hidden, and "Repayment period" and "Credit card" SHAP
  factors are shown as one: for a card they are the same fact.
- **A BNM rule decline is not a model decline.** It is logged with `decline_reason` empty and the rule
  in `rule_failed`.
""")
    rows = [dict(rule=k.replace("_", " "), value=v["value"], type=v["type"], source=v["source"])
            for k, v in CARD_POLICY.items()]
    st.dataframe(pd.DataFrame(rows).astype({"value": str}), width="stretch", hide_index=True)

    path = os.path.join(ROOT, "loan_offers", "card_offers.csv")
    if os.path.exists(path):
        offers = pd.read_csv(path)
        st.markdown(f"###### Card offers from product disclosure sheets ({len(offers)})")
        show = offers[["bank", "card", "annual_fee_rm", "rate_prompt_pct", "rate_other_pct",
                       "pds_date", "checked_on"]].rename(columns={
            "annual_fee_rm": "annual fee (RM)", "rate_prompt_pct": "rate if paid on time (%)",
            "rate_other_pct": "highest rate (%)", "pds_date": "PDS date", "checked_on": "checked"})
        st.dataframe(show, width="stretch", hide_index=True)
        stale = pd.to_datetime(offers["checked_on"], errors="coerce")
        if stale.notna().any():
            age = (pd.Timestamp.now() - stale.min()).days
            st.caption(f"Oldest check {age} days ago. Re-check the sheets before relying on the fees: "
                       "banks update their PDS without notice.")


# ── Fairness tab ───────────────────────────────────────────────
def car_fairness_section():
    st.markdown("##### Car check: fairness by age")
    st.caption("Age is a model input and also a rule (age at end of loan), so the two layers are "
               "measured separately. Gender is not a model input; its fairness is measured above.")
    try:
        h = _heldout()
        from model.car_policy import CAR_POLICY
    except Exception as e:
        st.info(f"Car fairness could not be computed: {e}")
        return
    from fairness.fairness_evaluator import DIR_THRESHOLD, EQUALIZED_ODDS_THRESHOLD

    st.markdown("###### Model layer, on held-out data")
    p, y, age = h["p"], h["y"], h["age"]
    clear = p < h["band_lo"]                     # no model flag at all
    below = p < h["thr"]                         # not at the line
    rows = []
    for lo, hi in AGE_BANDS:
        m = (age >= lo) & (age <= hi)
        if m.sum() == 0:
            continue
        rep, dft = m & (y == 0), m & (y == 1)
        rows.append({"age band": f"{lo}-{hi}" if hi < 70 else f"{lo}+", "rows": int(m.sum()),
                     "default rate": y[m].mean(), "no model flag": clear[m].mean(),
                     "below the line": below[m].mean(),
                     "repayers with no flag": clear[rep].mean() if rep.any() else np.nan,
                     "defaulters with no flag": clear[dft].mean() if dft.any() else np.nan})
    t = pd.DataFrame(rows)
    dir_val = t["no model flag"].min() / t["no model flag"].max()
    dir_line = t["below the line"].min() / t["below the line"].max()
    eod = max(t["repayers with no flag"].max() - t["repayers with no flag"].min(),
              t["defaulters with no flag"].max() - t["defaulters with no flag"].min())
    c0, c1, c2, c3 = st.columns(4)
    c0.metric("DIR, below the line", f"{dir_line:.3f}",
              delta="Pass" if dir_line >= DIR_THRESHOLD else "Fail",
              delta_color="normal" if dir_line >= DIR_THRESHOLD else "inverse",
              help="Lowest ÷ highest share of an age band below the model's line (no 'high risk' flag).")
    c1.metric("DIR, no model flag", f"{dir_val:.3f}",
              delta="Pass" if dir_val >= DIR_THRESHOLD else "Fail",
              delta_color="normal" if dir_val >= DIR_THRESHOLD else "inverse",
              help="Lowest ÷ highest share of an age band with no Borderline flag from the model at all.")
    c2.metric("EOD by age band", f"{eod:.3f}",
              delta="Pass" if eod <= EQUALIZED_ODDS_THRESHOLD else "Fail",
              delta_color="normal" if eod <= EQUALIZED_ODDS_THRESHOLD else "inverse",
              help="Largest gap between age bands in the share of repayers (or of defaulters) "
                   "who get no model flag.")
    c3.metric("Default rate, highest and lowest", f"{t['default rate'].max():.1%} / {t['default rate'].min():.1%}")
    fmt = {c: "{:.1%}" for c in t.columns if c not in ("age band", "rows")}
    st.dataframe(t.style.format(fmt), width="stretch", hide_index=True)
    st.caption("Younger applicants are flagged more often, and they also default more often in the data "
               "(default-rate column), so a low DIR is partly a real difference in risk. The EOD shows the "
               "model is still harder on young applicants who repaid than on older ones who repaid. "
               "Mitigation in the design: a model flag only ever gives Borderline, never Unlikely, and the "
               "result shows the reasons, so the applicant can still apply and the bank decides.")

    st.markdown("###### Rule layer: age at the end of the loan")
    lim, tmax = CAR_POLICY["max_age_at_end"]["value"], CAR_POLICY["max_tenure_new_years"]["value"]
    ages = [21, 30, 45, 55, 60, 61, 62, 63, 65, 68]
    rule = pd.DataFrame([{"age": a, "longest tenure allowed (new car)": max(0, min(tmax, lim - a)),
                          "effect": ("none" if lim - a >= tmax else
                                     "shorter tenure, higher instalment" if lim - a > 0 else "cannot apply")}
                         for a in ages])
    st.dataframe(rule, width="stretch", hide_index=True)
    st.caption(f"The rule is age + tenure ≤ {lim} ({CAR_POLICY['max_age_at_end']['source']}). It is a "
               f"disclosed bank-practice rule that only affects applicants over {lim - tmax}; it is "
               "applied to everyone the same way and the result screen shows the shorter tenure "
               "that would pass.")


# ── Live monitoring ────────────────────────────────────────────
def hbar(counts: pd.Series, title: str = "decisions"):
    """Horizontal bar chart with full category labels (st.bar_chart cuts long ones off)."""
    import plotly.graph_objects as go
    from ui.theme import style_fig, CHART
    counts = counts.sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", marker_color=CHART["brand"],
                           text=counts.values, textposition="outside"))
    fig.update_layout(height=60 + 34 * len(counts), margin=dict(l=10, r=40, t=10, b=30),
                      xaxis=dict(title=title, dtick=1 if counts.max() <= 10 else None),
                      yaxis=dict(automargin=True))
    st.plotly_chart(style_fig(fig), width="stretch")


def _stacked(table: pd.DataFrame):
    import plotly.graph_objects as go
    from ui.theme import style_fig, CHART
    from model.outcomes import LABEL, ELIGIBLE, IMPROVE, NOT_ELIGIBLE, CANNOT
    # Same outcome words as the applicant screen (model/outcomes.py); the old car band
    # names left this chart empty after the wording change
    colours = {LABEL[ELIGIBLE]: CHART["brand"], LABEL[IMPROVE]: CHART["warn"],
               LABEL[NOT_ELIGIBLE]: CHART["bad"], LABEL[CANNOT]: CHART["neutral"]}
    fig = go.Figure([go.Bar(name=c, x=table.index, y=table[c], marker_color=colours.get(c))
                     for c in colours if c in table])
    fig.update_layout(barmode="stack", height=300, margin=dict(l=10, r=10, t=10, b=30),
                      yaxis=dict(title="car checks"), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(style_fig(fig), width="stretch")


def add_product(df: pd.DataFrame) -> pd.DataFrame:
    if "loan_type" not in df:
        df["loan_type"] = None
    df["product"] = df["loan_type"].apply(product_label)
    return df


def product_mix(df: pd.DataFrame):
    mix = df.groupby("product").agg(decisions=("decision", "size"),
                                    approved=("decision", lambda s: (s == "Approved").mean()))
    mix["approved"] = (mix["approved"] * 100).round(0).astype(int).astype(str) + "%"
    st.dataframe(mix.reset_index().rename(columns={"approved": "approved / likely"}),
                 width="stretch", hide_index=True)


def rule_declines(df: pd.DataFrame):
    if "rule_failed" not in df or df["rule_failed"].dropna().empty:
        st.caption("No rule declines logged.")
        return
    ids = df["rule_failed"].dropna().str.split(",").explode()
    counts = ids.map(lambda r: CAR_RULE_NAMES.get(r, r)).value_counts().rename("decisions")
    hbar(counts)


def car_monitoring(df: pd.DataFrame):
    """Outcome bands over time and input-range flags for car checks."""
    car = df[df["loan_type"] == "car"].copy()
    if car.empty:
        st.caption("No car checks logged yet.")
        return
    from model.predict_car import OUTCOMES
    car["band"] = car["outcome_band"].map(OUTCOMES).fillna("Unknown")
    shares = car["band"].value_counts(normalize=True)
    cols = st.columns(len(OUTCOMES))
    for col, (key, label) in zip(cols, OUTCOMES.items()):
        col.metric(label, f"{shares.get(label, 0):.0%}")
    car["week"] = pd.to_datetime(car["created_at"]).dt.to_period("W").dt.start_time
    by_week = car.pivot_table(index="week", columns="band", values="prediction_id",
                              aggfunc="count", fill_value=0).sort_index()
    # Sort by date first, then label (as text "01 Dec" would sort before "24 Nov")
    by_week.index = by_week.index.strftime("week of %d %b")
    if len(by_week) > 1:
        _stacked(by_week)
        st.caption("Car outcomes per week. A shift in the mix with no change in rules or model "
                   "suggests the applicants have changed (drift).")
    else:
        st.caption("Outcomes per week: no data yet. The chart appears once car checks span two weeks.")
    flagged = (car["range_flags"].fillna(0) > 0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Car checks", f"{len(car):,}")
    c2.metric("With inputs outside the training data", f"{flagged.mean():.0%}",
              help="Share of car checks with at least one model input outside the held-out data's "
                   "1st-99th percentile. A rise means the model is being used beyond what it has seen.")
    c3.metric("Median model risk", f"{car['prob_default'].median() * 100:.1f}%")
    st.caption("A high share here is expected, not a bug. No car-loan dataset with repayment outcomes exists, so "
               "the car check reuses the repayment model trained on Home Credit cash loans. Car loans are far "
               "larger relative to income and run longer, so the loan-to-income and repayment ratios usually fall "
               "outside what that model saw. This is why the model can only move a car result to Needs "
               "improvement, never to Not eligible, and why the applicant is told when their figures are at the "
               "edge of the model's data.")
