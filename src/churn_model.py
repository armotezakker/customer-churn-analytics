from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.drop(columns=["Churn"])

    X = pd.get_dummies(df)
    return X, y


def main() -> None:
    X, y = load_and_prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=" * 60)
    print("MODEL EVALUATION (test set)")
    print("=" * 60)
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"F1 score:  {f1_score(y_test, y_pred):.4f}")
    print(f"AUC-ROC:   {roc_auc_score(y_test, y_proba):.4f}")

    print("\n" + "=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual: No Churn", "Actual: Churn"],
        columns=["Predicted: No Churn", "Predicted: Churn"],
    )
    print(cm_df)

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    # --- SHAP explainability ---
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    mean_abs_shap = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=X_test.columns
    ).sort_values(ascending=False)

    print("=" * 60)
    print("TOP 10 FEATURES BY MEAN |SHAP VALUE|")
    print("=" * 60)
    print(mean_abs_shap.head(10).to_string())

    mean_abs_shap.rename("mean_abs_shap").reset_index().rename(
        columns={"index": "feature"}
    ).to_csv(RESULTS_DIR / "shap_feature_importance.csv", index=False)

    plt.figure()
    shap.summary_plot(
        shap_values.values, X_test, max_display=15, show=False
    )
    plt.tight_layout()
    summary_path = RESULTS_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(
        shap_values.values, X_test, plot_type="bar", max_display=15, show=False
    )
    plt.tight_layout()
    importance_path = RESULTS_DIR / "shap_importance.png"
    plt.savefig(importance_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n[SHAP summary plot saved to {summary_path.relative_to(ROOT)}]")
    print(f"[SHAP importance plot saved to {importance_path.relative_to(ROOT)}]")


if __name__ == "__main__":
    main()
