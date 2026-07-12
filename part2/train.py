"""
Part 2: Supervised Machine Learning
Task: Predict diamond `price` (regression) from physical and quality attributes.
Input: data/diamonds_clean.csv (produced by Part 1's eda.py)

Run:
    python train.py

Produces:
    - Console output: train/test metrics for both models, cross-validation scores
    - model/best_model.joblib          (trained pipeline, ready to reload)
    - plots/*.png                      (predicted vs actual, residuals, feature importance,
                                         model comparison)
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

DATA_PATH = "data/diamonds_clean.csv"
PLOTS_DIR = "plots"
MODEL_DIR = "model"
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Natural quality ordering re-declared here since CSV doesn't retain dtype metadata
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z"]
ORDINAL_FEATURES = ["cut", "color", "clarity"]
TARGET = "price"


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"[load] shape: {df.shape}")
    return df


def build_pipeline(model):
    """
    Preprocessing: ordinal-encode cut/color/clarity using their natural
    quality ranking (rather than one-hot), since these are genuinely ordered
    categories and ordinal encoding keeps the feature space compact while
    preserving the rank information a tree/linear model can exploit.
    Numeric features pass through unchanged (tree models don't need scaling;
    for the linear model we rely on its coefficients being interpretable
    in raw units, which is fine for this comparison).
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("ordinal", OrdinalEncoder(categories=[CUT_ORDER, COLOR_ORDER, CLARITY_ORDER]),
             ORDINAL_FEATURES),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def evaluate(name, pipeline, X_train, y_train, X_test, y_test):
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")

    print(f"\n[{name}] Test RMSE: ${rmse:,.2f}")
    print(f"[{name}] Test MAE:  ${mae:,.2f}")
    print(f"[{name}] Test R^2:  {r2:.4f}")
    print(f"[{name}] 5-fold CV R^2: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    return {
        "name": name,
        "pipeline": pipeline,
        "preds": preds,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }


def plot_pred_vs_actual(y_test, preds, name, path):
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, preds, alpha=0.3, s=10, color="#3b6ea5")
    lims = [0, max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    plt.xlabel("Actual Price (USD)")
    plt.ylabel("Predicted Price (USD)")
    plt.title(f"Predicted vs Actual Price — {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_residuals(y_test, preds, name, path):
    residuals = y_test - preds
    plt.figure(figsize=(8, 5))
    plt.scatter(preds, residuals, alpha=0.3, s=10, color="#c44e52")
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("Predicted Price (USD)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"Residual Plot — {name}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_feature_importance(pipeline, feature_names, path):
    model = pipeline.named_steps["model"]
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances[order], y=np.array(feature_names)[order], color="#6a9fb5")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_model_comparison(results, path):
    names = [r["name"] for r in results]
    rmses = [r["rmse"] for r in results]
    r2s = [r["r2"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(x=names, y=rmses, ax=axes[0], color="#a5c8e1")
    axes[0].set_title("Test RMSE (lower is better)")
    axes[0].set_ylabel("RMSE (USD)")

    sns.barplot(x=names, y=r2s, ax=axes[1], color="#b5d6a7")
    axes[1].set_title("Test R^2 (higher is better)")
    axes[1].set_ylabel("R^2")
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    df = load_data()
    X = df[NUMERIC_FEATURES + ORDINAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"[split] train: {X_train.shape}, test: {X_test.shape}")

    results = []

    # Baseline: Linear Regression
    lr_pipeline = build_pipeline(LinearRegression())
    results.append(evaluate("LinearRegression", lr_pipeline, X_train, y_train, X_test, y_test))

    # Stronger model: Random Forest
    rf_pipeline = build_pipeline(
        RandomForestRegressor(
            n_estimators=200, max_depth=16, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        )
    )
    results.append(evaluate("RandomForest", rf_pipeline, X_train, y_train, X_test, y_test))

    # Plots for both models
    for r in results:
        safe_name = r["name"].lower()
        plot_pred_vs_actual(y_test, r["preds"], r["name"], f"{PLOTS_DIR}/pred_vs_actual_{safe_name}.png")
        plot_residuals(y_test, r["preds"], r["name"], f"{PLOTS_DIR}/residuals_{safe_name}.png")

    plot_model_comparison(results, f"{PLOTS_DIR}/model_comparison.png")

    rf_result = next(r for r in results if r["name"] == "RandomForest")
    plot_feature_importance(
        rf_result["pipeline"], ORDINAL_FEATURES + NUMERIC_FEATURES, f"{PLOTS_DIR}/feature_importance.png"
    )

    # Pick the best model by test R^2 and persist it
    best = max(results, key=lambda r: r["r2"])
    model_path = f"{MODEL_DIR}/best_model.joblib"
    joblib.dump(best["pipeline"], model_path)
    print(f"\n[save] best model ({best['name']}, R^2={best['r2']:.4f}) saved to {model_path}")

    # Summary table
    print("\n[summary] Model comparison:")
    summary_df = pd.DataFrame(
        [{"Model": r["name"], "Test RMSE": r["rmse"], "Test MAE": r["mae"],
          "Test R^2": r["r2"], "CV R^2 (mean)": r["cv_mean"], "CV R^2 (std)": r["cv_std"]}
         for r in results]
    )
    print(summary_df.to_string(index=False))
    summary_df.to_csv(f"{MODEL_DIR}/model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
