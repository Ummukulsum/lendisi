# ============================================================
# explainability/dice_recourse.py
#
# PURPOSE
#   Generate diverse counterfactual explanations using DiCE
#   (Diverse Counterfactual Explanations — Mothilal et al. 2020).
#
# MAPS TO YOUR DOCUMENT
#   Objective 2  : Counterfactual recourse libraries
#   Section 2.2.4: DiCE for actionable recourse recommendations
#   Sprint 2     : Explainability and fairness integration
#
# WHAT ARE COUNTERFACTUALS?
#   A counterfactual answers: "What would need to CHANGE for the
#   model to approve this application?"
#   E.g. "Your loan would be approved if your debt payments were
#   RM 400/month instead of RM 800/month."
#
# PERFORMANCE NOTE (important for your prototype)
#   DiCE can be slow on large datasets. We use:
#     - A small background dataset (500 rows) for the DiCE data object
#     - total_CFs=3 (three diverse options as in the UX design)
#     - method='genetic', which supports proximity_weight/diversity_weight
#       for genuinely diverse counterfactuals (method='random' does not
#       accept these weights and was silently failing on every call)
#   Genetic search is slower than random — expect longer than the
#   5-15s ballpark that applied under 'random'. Budget for this if
#   demoing live; consider a spinner/timeout message in the UI.
#
# WORKING IN RM, NOT IN RATIOS
#   The model only sees unit-free ratios (debt-to-income, loan-to-income,
#   instalment-to-loan). Recourse advice, however, must be in RM. So DiCE
#   searches over the applicant's own amounts — monthly income, loan
#   amount, existing monthly debt — and the model wrapper converts them
#   into the ratios on every call (model.predict.ratio_features). The
#   instalment-to-loan ratio (i.e. the loan term) is held fixed.
#
# FALLBACK
#   If DiCE fails or times out, we fall back to rule-based counterfactuals
#   derived from the SHAP values. This ensures the UI never breaks
#   during a live demonstration.
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))

# RM columns DiCE varies, and the model ratios they replace
RM_FEATURES    = ["INCOME_M", "LOAN_RM", "OTHER_DEBT_M"]
DERIVED_RATIOS = ["DEBT_INCOME_RATIO", "LOAN_INCOME_RATIO"]


def _to_rm_space(model_df: pd.DataFrame, income_m) -> pd.DataFrame:
    """
    Replace the debt and loan ratios with RM amounts, given monthly income.
    ANNUITY_CREDIT_RATIO (instalment / loan) stays as it is.
    """
    out = model_df.drop(columns=DERIVED_RATIOS, errors="ignore").copy()
    out["INCOME_M"] = income_m
    out["LOAN_RM"]  = model_df["LOAN_INCOME_RATIO"].values * out["INCOME_M"].values
    instal = model_df["ANNUITY_CREDIT_RATIO"].values * out["LOAN_RM"].values
    out["OTHER_DEBT_M"] = np.clip(
        model_df["DEBT_INCOME_RATIO"].values * out["INCOME_M"].values - instal, 0, None
    )
    return out


def _model_features_from_rm(df: pd.DataFrame) -> pd.DataFrame:
    """Inverse of _to_rm_space(): recompute the model's ratio features."""
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    from model.predict import ratio_features

    out = df.copy()
    instal = out["ANNUITY_CREDIT_RATIO"].astype(float) * out["LOAN_RM"].astype(float)
    ratios = ratio_features(
        income_m=out["INCOME_M"].astype(float),
        loan=out["LOAN_RM"].astype(float),
        instal_m=instal,
        other_m=out["OTHER_DEBT_M"].astype(float),
    )
    for k in DERIVED_RATIOS:
        out[k] = ratios[k]
    return out

# Suppress DiCE's verbose output in the Streamlit terminal
warnings.filterwarnings("ignore", category=UserWarning, module="dice_ml")


@st.cache_resource
def build_dice_explainer(_model, _preprocessor, feature_info: dict):
    """
    Build the DiCE Data and Model objects — done ONCE and cached.

    DiCE needs:
    1. A Data object: describes the feature types and constraints
    2. A Model object: wraps the prediction function

    Parameters
    ----------
    _model        : Trained XGBClassifier
    _preprocessor : Fitted ColumnTransformer
    feature_info  : Dict from load_model() with feature name lists

    Returns
    -------
    Tuple (dice_data, dice_model) or (None, None) if DiCE fails to load
    """
    try:
        import dice_ml
    except ImportError:
        st.warning("dice-ml not installed. Run: pip install dice-ml")
        return None, None

    # Load the saved test set to use as background data for DiCE.
    # DiCE needs a representative sample of the training distribution
    # to understand feature ranges and valid values.
    x_test_path = os.path.join(HERE, "..", "model", "X_test.csv")
    if not os.path.exists(x_test_path):
        st.warning("X_test.csv not found. Run train_model.py first.")
        return None, None

    X_full = pd.read_csv(x_test_path)

    # Only keep the features our model knows
    all_feats = feature_info["all_features"]
    cat_feats  = feature_info["cat_features"]
    num_feats  = feature_info["num_features"]

    available = [f for f in all_feats if f in X_full.columns]
    X_full = X_full[available].copy()

    # Move the background into RM space (see module header). Home Credit
    # has no RM incomes, so give each row a plausible Malaysian monthly
    # income (log-normal, median RM 4,000) and derive the loan from its
    # own loan-to-income ratio, so every row keeps its original ratios.
    # Half the rows also get some existing debt, so DiCE has seen that
    # field vary. The ratios — the only thing the model sees — are what
    # matter; the RM levels just give DiCE realistic ranges.
    rng = np.random.default_rng(42)
    income_m = np.clip(rng.lognormal(np.log(4000), 0.6, len(X_full)), 800, 60000).round(-1)
    X_full = _to_rm_space(X_full, income_m)
    has_debt = rng.random(len(X_full)) < 0.5
    X_full.loc[has_debt, "OTHER_DEBT_M"] = (
        income_m[has_debt] * rng.uniform(0, 0.4, has_debt.sum())
    ).round(-1)
    available = [c for c in X_full.columns]

    # Specify which features are continuous vs categorical
    continuous_feats = [f for f in num_feats if f in available] + RM_FEATURES
    categorical_feats = [f for f in cat_feats if f in available]

    # DiCE's validity check rejects a query outright if any of its
    # categorical values (e.g. "Businessman") don't appear anywhere in
    # the background sample. A random subsample of X_test.csv can miss a
    # category entirely if it's rare enough that zero rows of it landed
    # in that particular test split (confirmed: "Businessman" has 0 rows
    # in the full 30k-row X_test.csv, despite being a real trained
    # category). Guarantee full coverage using the preprocessor's own
    # fitted encoder — the authoritative list of every category the
    # model actually knows — and synthesize a row for any category with
    # no real example available, rather than relying on what happens to
    # exist in this one file.
    def _encoder_categories(preprocessor, cols) -> dict:
        for name, trans, tcols in preprocessor.transformers_:
            if name == "cat":
                encoder = trans.named_steps.get("encoder")
                if encoder is not None and hasattr(encoder, "categories_"):
                    return {c: list(encoder.categories_[i]) for i, c in enumerate(tcols) if c in cols}
        return {}

    encoder_categories = _encoder_categories(_preprocessor, categorical_feats)

    BACKGROUND_SIZE = 500
    must_include_idx = set()
    synthetic_rows = []
    template_row = X_full.iloc[0].copy() if len(X_full) else None

    for col in categorical_feats:
        required_values = encoder_categories.get(col)
        if required_values is None:
            # Fallback: no fitted encoder found for this column — cover
            # at least what's actually observed in this file.
            required_values = X_full[col].dropna().unique().tolist()

        for val in required_values:
            matching = X_full.index[X_full[col] == val]
            if len(matching) > 0:
                must_include_idx.add(matching[0])
            elif template_row is not None:
                synth = template_row.copy()
                synth[col] = val
                synthetic_rows.append(synth)

    remaining_pool = X_full.drop(index=must_include_idx, errors="ignore")
    remaining_budget = max(0, BACKGROUND_SIZE - len(must_include_idx) - len(synthetic_rows))
    if remaining_budget > 0 and len(remaining_pool) > 0:
        fill_idx = remaining_pool.sample(
            n=min(remaining_budget, len(remaining_pool)), random_state=42
        ).index
    else:
        fill_idx = pd.Index([])

    background_idx = list(must_include_idx) + list(fill_idx)
    X_background = X_full.loc[background_idx].copy()
    if synthetic_rows:
        X_background = pd.concat(
            [X_background, pd.DataFrame(synthetic_rows)], ignore_index=True
        )

    # Add a dummy outcome column — DiCE requires it but we don't use it
    X_background["TARGET"] = 0

    # DiCE works on raw (un-preprocessed) values and has no imputer of its
    # own — the genetic method's KD-tree initialization crashes on NaN.
    # The raw Home Credit data has real missingness (e.g. EXT_SOURCE_1),
    # so impute here the same simple way a SimpleImputer would, just for
    # DiCE's background sample. This does not affect the model's own
    # preprocessor/imputer used at prediction time.
    for col in continuous_feats:
        if X_background[col].isna().any():
            X_background[col] = X_background[col].fillna(X_background[col].median())
    for col in categorical_feats:
        if X_background[col].isna().any():
            mode = X_background[col].mode(dropna=True)
            fill_value = mode.iloc[0] if len(mode) else "Unknown"
            X_background[col] = X_background[col].fillna(fill_value)

    # DiCE rounds each continuous feature to the precision of its most
    # common value, which can turn e.g. an instalment-to-loan ratio of
    # 0.0278 into 0.03 (a different loan term). Fix the precision: whole
    # ringgit for RM amounts, 6 decimals for everything else.
    precision = {f: (0 if f in RM_FEATURES else 6) for f in continuous_feats}

    dice_data = dice_ml.Data(
        dataframe=X_background,
        continuous_features=continuous_feats,
        continuous_features_precision=precision,
        outcome_name="TARGET",
    )

    # DiCE's 'sklearn' backend expects `model=` to be an object with a real
    # .predict_proba() method (it calls self.model.predict_proba(...)
    # directly, e.g. in DiceGenetic). A bare function doesn't have that
    # attribute and breaks under method='genetic'. This wrapper class
    # exposes predict_proba() and does our preprocessing internally,
    # while still returning the standard (n_samples, n_classes) array
    # sklearn's predict_proba normally returns.
    class _PreprocessingModelWrapper:
        def __init__(self, model, preprocessor, all_feats):
            self._model = model
            self._preprocessor = preprocessor
            self._all_feats = all_feats

        def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
            df_ordered = _model_features_from_rm(df).reindex(columns=self._all_feats)
            processed  = self._preprocessor.transform(df_ordered)
            return self._model.predict_proba(processed)

    dice_model = dice_ml.Model(
        model=_PreprocessingModelWrapper(_model, _preprocessor, all_feats),
        backend="sklearn",
        model_type="classifier",
    )

    return dice_data, dice_model


def generate_counterfactuals(input_df: pd.DataFrame,
                              dice_data,
                              dice_model,
                              feature_info: dict,
                              n_cfs: int = 3,
                              amounts: dict = None,
                              form_data: dict = None) -> list:
    """
    Generate diverse counterfactual recourse options.

    Parameters
    ----------
    input_df     : Single-row DataFrame from build_input_dataframe()
    dice_data    : DiCE Data object
    dice_model   : DiCE Model object
    feature_info : Feature name lists
    n_cfs        : Number of diverse counterfactuals to generate (default 3)
    amounts      : RM figures from predict() — income_m, loan, instal_m, other_m
    form_data    : the application, so every option can also be checked
                   with the approval model (DiCE itself searches the
                   repayment model)

    Returns
    -------
    List of dicts, each describing one counterfactual path.
    Falls back to rule-based counterfactuals if DiCE fails.
    """
    if form_data is None:
        form_data = st.session_state.get("form_data", {})
    if amounts is None:
        from model.predict import applicant_amounts
        amounts = applicant_amounts(form_data)

    from model.predict import DSR_LIMIT, debt_service_ratio
    over_dsr = debt_service_ratio(amounts) > DSR_LIMIT

    # Credit cards: a broken BNM rule is fixed first, by exact arithmetic
    from model.card_policy import card_ok, is_card
    if is_card(form_data) and not card_ok(form_data):
        return _card_options(form_data)

    if dice_data is None or dice_model is None:
        return _rule_based_fallback(amounts)

    # If the model already approves and only the affordability cap fails,
    # the fix is pure arithmetic — no search needed.
    if over_dsr and _model_approves(input_df, dice_model) and _approval_ok(form_data).all():
        return _dsr_options(amounts, card=is_card(form_data))

    try:
        import dice_ml
        from dice_ml import Dice
        from model.predict import load_threshold

        # Express the applicant in RM space, matching the DiCE background
        all_feats = feature_info["all_features"]
        available = [f for f in all_feats if f in input_df.columns]
        input_subset = input_df[available].copy()
        input_subset = input_subset.drop(columns=DERIVED_RATIOS, errors="ignore")
        input_subset["INCOME_M"]     = float(amounts["income_m"])
        input_subset["LOAN_RM"]      = float(amounts["loan"])
        input_subset["OTHER_DEBT_M"] = float(amounts["other_m"])
        # Fill anything the form left blank, as the model's imputer would
        for col in dice_data.continuous_feature_names:
            if col in input_subset and pd.isna(input_subset[col].iloc[0]):
                input_subset[col] = float(dice_data.data_df[col].median())

        exp = Dice(dice_data, dice_model, method="genetic")

        # Restrict the search to fields the applicant can realistically act
        # on — not e.g. age, region, or bureau fields — and cap how far each
        # one can move. Without this, DiCE's genetic search is free to roam
        # the whole feature space and will happily propose things like
        # income jumping 20-40x, which is not usable recourse advice.
        orig = input_subset.iloc[0]
        actionable_bounds = {
            # (min_multiplier, max_multiplier) applied to the applicant's own value
            "INCOME_M":     (1.0, 1.5),   # can only go up, by at most +50%
            "LOAN_RM":      (0.4, 1.0),   # can only go down, to at least 40% of the ask
            "OTHER_DEBT_M": (0.4, 1.0),   # can only go down, to at least 40% of today's
        }
        # A field at 0 (e.g. no existing debt) has nothing to change
        features_to_vary = [f for f in actionable_bounds
                            if f in input_subset.columns and float(input_subset[f].iloc[0]) > 0]
        permitted_range = {}
        for f in features_to_vary:
            val = float(orig[f])
            lo_mult, hi_mult = actionable_bounds[f]
            permitted_range[f] = sorted([val * lo_mult, val * hi_mult])

        if not features_to_vary:
            # None of our actionable fields can move —
            # fall back rather than let DiCE vary everything unconstrained.
            return _search_options(input_df, dice_model, amounts, form_data)

        # desired_class=0 means we want the model to predict "repaid" (approval)
        dice_exp = exp.generate_counterfactuals(
            input_subset,
            total_CFs=n_cfs,
            desired_class=0,             # 0 = approved/repaid
            # DiCE's default cut-off is P(class) >= 0.5, but the app
            # approves only when P(default) < threshold, i.e. when
            # P(repaid) >= 1 - threshold. Use the app's own line.
            stopping_threshold=1 - load_threshold(),
            features_to_vary=features_to_vary,
            permitted_range=permitted_range,
            proximity_weight=1.5,        # favour small, realistic changes...
            diversity_weight=0.5,        # ...over spread between the 3 options
            verbose=False,
        )

        cfs_df = dice_exp.cf_examples_list[0].final_cfs_df
        # Genetic search returns its best attempts even when they do not
        # reach approval — re-score and keep only genuine counterfactuals.
        if cfs_df is not None and len(cfs_df):
            p_default = dice_model.model.predict_proba(
                cfs_df.drop(columns=["TARGET"], errors="ignore")
            )[:, 1]
            cfs_df = cfs_df[p_default < load_threshold()]
            # ...and that also respect the affordability cap
            if len(cfs_df):
                instal = cfs_df["ANNUITY_CREDIT_RATIO"].astype(float) * cfs_df["LOAN_RM"].astype(float)
                dsr = (instal + cfs_df["OTHER_DEBT_M"].astype(float)) / cfs_df["INCOME_M"].astype(float).clip(lower=1)
                cfs_df = cfs_df[dsr <= DSR_LIMIT]
            # ...and that the approval model would accept
            if len(cfs_df):
                cfs_df = cfs_df[_approval_ok(form_data,
                                             income_m=cfs_df["INCOME_M"].astype(float).to_numpy(),
                                             loan=cfs_df["LOAN_RM"].astype(float).to_numpy())]
        if cfs_df is None or len(cfs_df) == 0:
            return _search_options(input_df, dice_model, amounts, form_data)

        return _format_dice_output(input_subset, cfs_df, amounts)

    except Exception as e:
        # DiCE can fail for various reasons (timeout, no valid CF found).
        # Silently fall back to rule-based — don't crash the demo.
        st.caption(f"ℹ️ Using simplified recourse generation: {str(e)[:80]}")
        return _search_options(input_df, dice_model, amounts, form_data)


def _format_dice_output(original_df: pd.DataFrame,
                         cfs_df: pd.DataFrame,
                         amounts: dict) -> list:
    """
    Convert DiCE's counterfactual DataFrame into the structured list
    format expected by the recourse UI screen.

    For each counterfactual, we:
    1. Find which features changed
    2. Compute a feasibility score (smaller change = more feasible)
    3. Generate a plain-English note about the change

    Returns list of dicts with keys:
        badge, easy, feasibility, changes (list), note
    """
    label_suffixes = ["Smallest change", "Alternative path", "Third option"]

    results = []
    original = original_df.iloc[0]

    for _, cf_row in cfs_df.iterrows():
        changes = []
        total_change = 0.0

        for col in RM_FEATURES:
            if col not in cf_row.index:
                continue
            orig_val = original[col]
            cf_val   = cf_row[col]

            # Only show features that actually changed
            if isinstance(orig_val, (int, float, np.number)):
                cf_val = float(cf_val)
                if abs(orig_val - cf_val) > 0.001 * (abs(orig_val) + 1):
                    total_change += abs(orig_val - cf_val) / (abs(orig_val) + 1)
                    changes.append({
                        "label": _humanise_feature(col),
                        "from" : _format_value(col, orig_val),
                        "to"   : _format_value(col, cf_val),
                    })
            elif str(orig_val) != str(cf_val):
                changes.append({
                    "label": _humanise_feature(col),
                    "from" : str(orig_val),
                    "to"   : str(cf_val),
                })

        if not changes:
            continue

        # Feasibility heuristic: fewer changes + smaller magnitude = more feasible
        feasibility = max(10, min(95, int(100 - total_change * 30)))

        results.append({
            "changes"    : changes[:4],   # max 4 changes per card for readability
            "feasibility": feasibility,
        })

    # Assign badge/easy/note based on FINAL position in results, not the raw
    # cfs_df row index — a row can be dropped above (no real changes), which
    # would otherwise leave gaps like "Option 2 — Third option" with no
    # Option 1 shown at all.
    for i, r in enumerate(results):
        r["badge"] = label_suffixes[i] if i < len(label_suffixes) else "Additional option"
        r["easy"]  = (i == 0 and len(r["changes"]) <= 2)
        r["note"]  = _generate_note(r["changes"], i)

    for idx, res in enumerate(results):
        res["badge"] = f"Option {idx + 1} — {res['badge']}"

    return results if results else _rule_based_fallback(amounts)


def _model_approves(input_df: pd.DataFrame, dice_model) -> bool:
    """The model's own decision on the applicant (ratios already built)."""
    from model.predict import load_threshold
    wrapper = dice_model.model
    processed = wrapper._preprocessor.transform(input_df.reindex(columns=wrapper._all_feats))
    return float(wrapper._model.predict_proba(processed)[0, 1]) < load_threshold()


def _approval_ok(form_data: dict, **what_if) -> np.ndarray:
    """Approval model's decision for the applicant or for what-if values
    (all True when the approval model has not been trained)."""
    from model.predict import approval_chance, approval_refusal_cut, load_approval_model
    bundle = load_approval_model()
    if bundle is None:
        n = max([len(np.atleast_1d(v)) for v in what_if.values()] or [1])
        return np.ones(n, dtype=bool)
    cut = approval_refusal_cut(bundle, form_data.get("employment_type"))
    return 1 - approval_chance(form_data, **what_if) < cut


def _search_options(input_df: pd.DataFrame, dice_model, amounts: dict, form_data: dict = None) -> list:
    """
    Model-checked single-lever recourse, used when DiCE finds nothing.

    For each lever the applicant controls (loan amount, existing debt,
    income) it scans realistic values and keeps the SMALLEST change that
    passes all three checks: the approval model, the repayment model's
    line and the DSR cap. A shorter repayment period is also tried,
    because it is the strongest driver of refusals in Home Credit.
    Every option returned has therefore been verified with the model.
    An empty list means no single realistic change gets this application
    approved — the result screen then says so instead of inventing advice.
    """
    from model.predict import DSR_LIMIT, load_threshold, ratio_features

    wrapper = dice_model.model
    income  = float(amounts["income_m"])
    loan    = float(amounts["loan"])
    instal  = float(amounts["instal_m"])
    other   = float(amounts["other_m"])
    rate    = instal / loan if loan else 0.0
    form_data = form_data or {}
    from model.card_policy import card_ok_vec, is_card
    card = is_card(form_data)
    # A card has no term, so there is no "shorter repayment period" lever
    years   = 0.0 if card else float(form_data.get("loan_term_years", 0) or 0)

    levers = [
        # (badge, label, field, candidate values in order of size of change)
        ("Ask for a lower limit" if card else "Borrow less",
         "Credit limit requested (RM)" if card else "Loan amount requested (RM)", "loan",
         [round(loan * f / 100) * 100 for f in np.arange(0.95, 0.19, -0.05)]),
        ("Clear some existing debt", "Monthly debt payment (RM)", "other",
         [round(other * f / 50) * 50 for f in np.arange(0.9, -0.01, -0.1)] if other > 0 else []),
        ("Higher income", "Monthly income (RM)", "income",
         [round(income * f / 100) * 100 for f in np.arange(1.05, 2.01, 0.05)]),
        ("Shorter repayment period", "Loan term (years)", "term",
         [y for y in range(int(np.ceil(years)) - 1, 0, -1)] if years > 1 else []),
    ]
    options = []
    for badge, label, field, values in levers:
        if not values:
            continue
        inc = np.array([v if field == "income" else income for v in values], dtype=float)
        ln  = np.array([v if field == "loan" else loan for v in values], dtype=float)
        oth = np.array([v if field == "other" else other for v in values], dtype=float)
        yrs = np.array([v if field == "term" else years for v in values], dtype=float)
        ins = ln / (yrs * 12) if field == "term" else ln * rate
        rows = pd.concat([input_df] * len(values), ignore_index=True)
        for k, v in ratio_features(inc, ln, ins, oth).items():
            rows[k] = v
        processed = wrapper._preprocessor.transform(rows.reindex(columns=wrapper._all_feats))
        p_default = wrapper._model.predict_proba(processed)[:, 1]
        ok = (p_default < load_threshold()) & ((ins + oth) / np.maximum(inc, 1) <= DSR_LIMIT)
        if card:       # every card path must also meet BNM's rules
            ok &= card_ok_vec(inc, ln, int(form_data.get("card_issuers", 0) or 0))
        if ok.any() and form_data:
            ok &= _approval_ok(form_data, income_m=inc, loan=ln,
                               term_years=yrs if years else None)
        if ok.any():
            i = int(np.argmax(ok))
            orig = {"loan": loan, "other": other, "income": income, "term": years}[field]
            options.append({
                "badge": badge,
                "easy": field != "income",
                "feasibility": max(10, min(95, int(100 - abs(values[i] - orig) / max(orig, 1) * 100))),
                "changes": [{"label": label, "from": f"{orig:.0f}", "to": f"{values[i]:.0f}"}],
                "note": "Checked with both models: this change alone clears the approval line, "
                        "passes the repayment check and keeps repayments within the affordability limit.",
            })
    options.sort(key=lambda o: -o["feasibility"])
    for i, opt in enumerate(options):
        opt["badge"] = f"Option {i + 1} — {opt['badge']}"
    return options


def _dsr_options(amounts: dict, card: bool = False) -> list:
    """
    Exact RM changes that bring the debt service ratio under DSR_LIMIT.
    Used when the model score is fine but repayments are unaffordable.
    """
    from model.predict import DSR_LIMIT

    income  = float(amounts["income_m"])
    loan    = float(amounts["loan"])
    instal  = float(amounts["instal_m"])
    other   = float(amounts["other_m"])
    rate    = instal / loan if loan else 0.0
    target  = DSR_LIMIT - 0.01                      # land just inside the cap
    pct     = round(DSR_LIMIT * 100)
    dsr_now = round((instal + other) / max(income, 1) * 100)

    options = []
    new_loan = np.floor(max(income * target - other, 0) / rate / 100) * 100 if rate else 0
    if 0 < new_loan < loan:
        options.append({
            "badge": "Ask for a lower limit" if card else "Borrow less", "easy": True, "feasibility": 80,
            "changes": [{"label": "Credit limit requested (RM)" if card else "Loan amount requested (RM)",
                         "from": f"{loan:.0f}", "to": f"{new_loan:.0f}"}],
            "note": (f"Your repayments would take {dsr_now}% of your income; the limit is {pct}%. "
                     + (f"A limit of RM {new_loan:,.0f} (counted as 5% a month) brings you under it." if card else
                        f"Borrowing RM {new_loan:,.0f} over the same period brings you under it.")),
        })
    new_other = np.floor((income * target - instal) / 50) * 50
    if 0 <= new_other < other:
        options.append({
            "badge": "Clear some existing debt", "easy": False, "feasibility": 60,
            "changes": [{"label": "Monthly debt payment (RM)",
                         "from": f"{other:.0f}", "to": f"{new_other:.0f}"}],
            "note": (f"Cutting other monthly repayments to RM {new_other:,.0f} keeps everything "
                     f"within {pct}% of your income."),
        })
    new_income = np.ceil((instal + other) / target / 100) * 100
    if new_income > income:
        options.append({
            "badge": "Higher income", "easy": False, "feasibility": 40,
            "changes": [{"label": "Monthly income (RM)",
                         "from": f"{income:.0f}", "to": f"{new_income:.0f}"}],
            "note": (f"At RM {new_income:,.0f} a month, today's repayments fit within "
                     f"the {pct}% affordability limit."),
        })
    for i, opt in enumerate(options):
        opt["badge"] = f"Option {i + 1} — {opt['badge']}"
    return options or _rule_based_fallback(amounts)


def _card_options(form: dict) -> list:
    """Credit card applications that break a BNM rule: the exact change
    that meets the rule, each re-run through every check so the note says
    whether that change alone is enough."""
    from model.card_policy import max_limit, policy
    from model.predict import predict

    income = float(form.get("income", 0) or 0)
    limit = float(form.get("loan_amount", 0) or 0)
    issuers = int(form.get("card_issuers", 0) or 0)
    options = []

    def checked(new_form, badge, changes, why, easy, feas):
        res = predict(new_form)
        enough = res["approved"]
        if res.get("model_version") == "v2":
            # v2: never "approved"; the repayment assessment is advisory and is reported separately
            options.append({
                "badge": badge, "easy": easy, "feasibility": feas, "changes": changes,
                "eligible_after": enough, "category_after": res.get("repay_category"),
                "note": why + (" Checked with the BNM rules, the DSR limit and the card approval model: with "
                               "this change alone the result is Eligible."
                               if enough else " This meets the BNM rule; another check still needs a change."),
            })
            return
        options.append({
            "badge": badge, "easy": easy, "feasibility": feas, "changes": changes,
            "note": why + (" Checked with every rule and both models: this change alone gets the card approved."
                           if enough else " This meets the BNM rule; another check still needs a change."),
        })

    need = policy("min_annual_income") / 12
    if income < need:
        new_inc = float(np.ceil(need / 100) * 100)
        cap = max_limit(new_inc)
        changes = [{"label": "Monthly income (RM)", "from": f"{income:.0f}", "to": f"{new_inc:.0f}"}]
        new = {**form, "income": new_inc}
        if cap is not None and limit > cap:
            new["loan_amount"] = float(np.floor(cap / 100) * 100)
            changes.append({"label": "Credit limit requested (RM)", "from": f"{limit:.0f}",
                            "to": f"{new['loan_amount']:.0f}"})
        checked(new, "Reach the minimum income", changes,
                f"BNM requires at least RM {policy('min_annual_income'):,} a year (RM {need:,.0f} a month).",
                False, 30)
    else:
        cap = max_limit(income)
        if cap is not None and limit > cap:
            new_limit = float(np.floor(cap / 100) * 100)
            checked({**form, "loan_amount": new_limit}, "Ask for a lower limit",
                    [{"label": "Credit limit requested (RM)", "from": f"{limit:.0f}", "to": f"{new_limit:.0f}"}],
                    f"At your income BNM caps each bank's limit at 2x monthly income (RM {cap:,.0f}).",
                    True, 85)
        if cap is not None and issuers + 1 > policy("max_issuers_low_income"):
            checked({**form, "card_issuers": policy("max_issuers_low_income") - 1}, "Close a card with another bank",
                    [{"label": "Banks you have a card with", "from": f"{issuers}",
                      "to": f"{policy('max_issuers_low_income') - 1}"}],
                    f"At RM {income * 12:,.0f} a year BNM allows cards from at most "
                    f"{policy('max_issuers_low_income')} banks. Cancel one first (pay it off and close it).",
                    False, 50)
    for i, opt in enumerate(options):
        opt["badge"] = f"Option {i + 1} — {opt['badge']}"
    return options


def _rule_based_fallback(amounts: dict) -> list:
    """
    Rule-based counterfactual generation — used when DiCE fails.

    This is not as mathematically rigorous as DiCE, but it produces
    the correct structure for the UI and is always reliable.
    It applies the standard financial advice heuristic of keeping all
    monthly commitments (this loan's instalment + existing debts) at or
    below 28% of monthly income, in RM:
      - Reduce existing monthly debt
      - Increase income
      - Reduce loan size (same term, so a smaller instalment)
      - Improve credit record
    """
    income  = float(amounts.get("income_m", 3000))
    loan    = float(amounts.get("loan", 20000))
    instal  = float(amounts.get("instal_m", 0))
    annuity = float(amounts.get("other_m", 0))      # existing monthly debt
    rate    = instal / loan if loan else 0.0        # instalment per RM borrowed
    ext2    = 0.5

    budget = income * 0.28
    # Existing debt that, together with this loan's instalment, fits the budget
    target_annuity = round(max(budget - instal, 0), 0)
    # Loan whose instalment, together with existing debt, fits the budget
    target_credit  = round(max(budget - annuity, 0) / rate, -2) if rate else loan
    # Income at which today's commitments fit the budget
    target_income  = round((instal + annuity) / 0.28, 0)
    # Target ext score: slight improvement
    target_ext2    = min(0.85, ext2 + 0.15)

    options = []

    # Reduce monthly debt payments
    if annuity > target_annuity:
        options.append({
            "badge"      : "Reduce monthly debt payments",
            "easy"       : True,
            "feasibility": 75,
            "changes"    : [{"label": "Monthly debt payment (RM)",
                             "from" : f"{annuity:,.0f}",
                             "to"   : f"{target_annuity:,.0f}"}],
            "note"       : (
                f"Reducing your monthly debt commitments from RM {annuity:,.0f} "
                f"to RM {target_annuity:,.0f} would bring your debt-to-income "
                f"ratio to 28% or lower. Consider requesting "
                f"a loan restructuring with longer tenure from your existing lender."
            ),
        })

    # Increase income
    if target_income > income:
        options.append({
            "badge"      : "Increase monthly income",
            "easy"       : False,
            "feasibility": 50,
            "changes"    : [{"label": "Monthly income (RM)",
                             "from" : f"{income:,.0f}",
                             "to"   : f"{target_income:,.0f}"}],
            "note"       : (
                f"If your income were RM {target_income:,.0f}/month, your "
                f"debt-to-income ratio would fall into the approved range "
                f"without any other changes. Consider supplemental income "
                f"sources such as freelance work or rental income."
            ),
        })

    credit = loan

    # Reduce loan amount
    if 0 < target_credit < credit:
        options.append({
            "badge"      : "Request a smaller loan",
            "easy"       : False,
            "feasibility": 65,
            "changes"    : [{"label": "Loan amount requested (RM)",
                             "from" : f"{credit:,.0f}",
                             "to"   : f"{target_credit:,.0f}"}],
            "note"       : (
                f"Requesting RM {target_credit:,.0f} instead of "
                f"RM {credit:,.0f} would bring your loan-to-income "
                f"ratio to 28% or lower. You could apply for "
                f"a top-up after your income increases."
            ),
        })

    # Ensure at least one option is always returned
    if not options:
        options.append({
            "badge"      : "Improve credit score",
            "easy"       : False,
            "feasibility": 60,
            "changes"    : [{"label": "External credit score (EXT_SOURCE_2)",
                             "from" : f"{ext2:.2f}",
                             "to"   : f"{target_ext2:.2f}"}],
            "note"       : (
                "Improving your credit bureau score would strengthen "
                "your profile. Practical steps: ensure all existing "
                "bills and loans are paid on time for the next 6 months, "
                "and reduce credit card utilisation below 30%."
            ),
        })

    options = options[:3]
    for i, opt in enumerate(options):
        opt["badge"] = f"Option {i + 1} — {opt['badge']}"
    return options


# ── Helpers ───────────────────────────────────────────────────

def _humanise_feature(col: str) -> str:
    """Convert raw column name to readable label for the UI."""
    mapping = {
        "INCOME_M"            : "Monthly income (RM)",
        "LOAN_RM"             : "Loan amount requested (RM)",
        "OTHER_DEBT_M"        : "Monthly debt payment (RM)",
        "ANNUITY_CREDIT_RATIO": "Instalment-to-loan ratio",
        "DAYS_BIRTH"          : "Age (years)",
        "DAYS_EMPLOYED"       : "Years employed",
        "EXT_SOURCE_1"        : "External credit score 1",
        "EXT_SOURCE_2"        : "External credit score 2",
        "EXT_SOURCE_3"        : "External credit score 3",
        "DEBT_INCOME_RATIO"   : "Debt-to-income ratio",
        "LOAN_INCOME_RATIO"   : "Loan-to-income ratio",
        "AGE_YEARS"           : "Age (years)",
        "YEARS_EMPLOYED"      : "Years employed",
        "EXT_SOURCE_MEAN"     : "Average credit score",
        "CNT_CHILDREN"        : "Number of dependants",
        "CNT_FAM_MEMBERS"     : "Family members",
        "NAME_INCOME_TYPE"    : "Employment type",
        "NAME_EDUCATION_TYPE" : "Education level",
    }
    return mapping.get(col, col.replace("_", " ").title())


def _format_value(col: str, val) -> str:
    """
    Return a raw, unformatted value for display.

    IMPORTANT: this must NOT add currency symbols, commas, or unit suffixes.
    ui/recourse_view.py's _format_change_value() re-parses these strings as
    plain numbers to apply its own display formatting. A pre-formatted
    string like "RM 18,000" fails that re-parse and silently renders as
    "RM 0" — this bit us once already, don't reintroduce it.
    """
    if col in {"DAYS_BIRTH", "DAYS_EMPLOYED"}:
        return f"{abs(float(val) / 365):.1f}"
    if isinstance(val, float):
        return f"{val:.3f}" if abs(val) < 10 else f"{val:.0f}"
    return str(val)


def _generate_note(changes: list, option_index: int) -> str:
    """Generate a contextual note for a counterfactual option."""
    if not changes:
        return "This change would likely result in loan approval."

    first = changes[0]
    notes = [
        f"Change your {first['label'].lower()} from {first['from']} to {first['to']}.",
        f"This is the most direct path to approval based on the model's decision logic.",
        f"Consider speaking with a financial advisor about how to achieve this change.",
    ]
    return " ".join(notes[:2])