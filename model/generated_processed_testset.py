# ============================================================
# model/generate_processed_testset.py
#
# ONE-OFF FIX — run this once if you already have a trained model
# but are missing model/X_test_processed.pkl (needed by
# explainability/shap_explainer.py::explain_global() for the
# analyst dashboard's Global SHAP tab).
#
#
# USAGE
#   cd model/
#   python generate_processed_testset.py
#
# Looks for X_test as either X_test.csv or X_test.pkl — whichever
# you actually have. Requires preprocessor.pkl to already exist.
# ============================================================

import os
import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

preprocessor_path = os.path.join(HERE, "preprocessor.pkl")
csv_path          = os.path.join(HERE, "X_test.csv")
pkl_path          = os.path.join(HERE, "X_test.pkl")
out_path          = os.path.join(HERE, "X_test_processed.pkl")


def load_X_test():
    if os.path.exists(csv_path):
        print(f"Loading {csv_path}")
        return pd.read_csv(csv_path)
    if os.path.exists(pkl_path):
        print(f"Loading {pkl_path}")
        return joblib.load(pkl_path)
    raise FileNotFoundError(
        "Neither X_test.csv nor X_test.pkl found in model/. "
        "You need the raw (un-preprocessed) test set from your training run."
    )


def main():
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(
            "preprocessor.pkl not found in model/. "
            "This script needs the fitted preprocessor from your training run."
        )

    preprocessor = joblib.load(preprocessor_path)
    X_test = load_X_test()

    print(f"X_test shape: {X_test.shape}")
    X_test_processed = preprocessor.transform(X_test)

    joblib.dump(X_test_processed, out_path)
    print(f"✅ Saved {out_path}")
    print(f"   Processed shape: {X_test_processed.shape}")


if __name__ == "__main__":
    main()