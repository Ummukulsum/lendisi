"""Sample profiles (ui/samples.py) fill the forms with valid answers.

Run from the project root:  python -m pytest tests/test_samples.py -q
Checks only that each sample can be scored without an error; it says nothing about
which outcome a sample should get (that depends on the model set)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest  # noqa: E402

from ui.samples import SAMPLES  # noqa: E402


@pytest.mark.parametrize("key", [k for k, s in SAMPLES.items() if s["loan_type"] in ("personal", "credit_line")])
def test_personal_and_card_samples_score(key):
    from model.predict_v2 import predict, with_instalment
    s = SAMPLES[key]
    form = {**s["data"], "loan_type": s["loan_type"]}
    form.setdefault("loan_term_years", 0)
    r = predict(with_instalment({**form, "late_payments": None}))
    assert r["headline_reason"] in ("card", "dsr", "approval", "eligible")


@pytest.mark.parametrize("key", [k for k, s in SAMPLES.items() if s["loan_type"] == "msme"])
def test_business_samples_score(key):
    from model.predict_msme import assess, validate
    form = SAMPLES[key]["data"]
    assert validate(form) == []
    assert "approved" in assess(dict(form))


@pytest.mark.parametrize("key", [k for k, s in SAMPLES.items() if s["loan_type"] == "car"])
def test_car_samples_use_the_form_fields(key):
    from ui.car_view import DEFAULTS
    assert set(SAMPLES[key]["data"]) == set(DEFAULTS)
    from model.predict_car import assess
    assert assess(dict(SAMPLES[key]["data"]))["outcome"] in ("likely", "borderline", "unlikely", "not_possible")


def test_labels_do_not_promise_an_outcome():
    for s in SAMPLES.values():
        low = s["label"].lower()
        assert not any(w in low for w in ("eligible", "approved", "declined", "rejected"))
