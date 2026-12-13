# ============================================================
# model/model_version.py — which model generation the app uses
#
#   LENDISI_MODEL_VERSION=v2  (default) the closed v2 models:
#       approval   model/v2/approval_v2_{cash,card}_D_*   (closed 13 Dec 2026)
#       repayment  model/v2/repay_v2_D1_*                 (closed 12 Dec 2026), advisory only
#       business   model/v2/msme_v2_candidate_*           (locked 11 Dec 2026)
#   LENDISI_MODEL_VERSION=v1  the original models in model/, unchanged
#
# Set it as an environment variable or as a top-level key in
# .streamlit/secrets.toml (Streamlit exposes top-level secrets as
# environment variables). LENDISI_MSME_MODEL, if set, still overrides
# the business model on its own.
# ============================================================

import os

VERSIONS = ("v1", "v2")
DEFAULT = "v2"


def _setting(name):
    v = os.environ.get(name)
    if v:
        return v.strip().lower()
    try:                                  # secrets.toml when running under Streamlit
        import streamlit as st
        v = st.secrets.get(name)
        if v:
            return str(v).strip().lower()
    except Exception:                     # no secrets file, or not in Streamlit
        pass
    return None


def model_version() -> str:
    """'v2' (default) or 'v1'."""
    v = _setting("LENDISI_MODEL_VERSION")
    return v if v in VERSIONS else DEFAULT


def is_v2() -> bool:
    return model_version() == "v2"
