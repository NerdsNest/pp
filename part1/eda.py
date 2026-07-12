"""
Part 1: Data Preparation and Exploration
Dataset: Diamonds (53,940 rows, 10 columns)
Source: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv
         (original source: ggplot2 'diamonds' dataset)

Run:
    python eda.py

Produces:
    - Console summary of cleaning steps and key statistics
    - data/diamonds_clean.csv  (cleaned dataset used by Part 2)
    - plots/*.png              (all required EDA visualisations)
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

RAW_PATH = "diamonds.csv"
CLEAN_DIR = "data"
PLOTS_DIR = "plots"

os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_raw(path=RAW_PATH):
    df = pd.read_csv(path)
    print(f"[load] raw shape: {df.shape}")
    return df


def clean(df):
    """
    Cleaning steps and rationale:
      1. Drop exact duplicate rows (146 found) -- likely re-entered records,
         not meaningful repeated observations.
      2. Drop rows where x, y, or z (physical dimensions in mm) are zero --
         these are data-entry errors; a diamond cannot have zero length/width/depth.
      3. Drop rows where y or z are extreme outliers (> 3x the 99th percentile)
         -- e.g. y = 58.9mm next to a typical range of 3-9mm is almost certainly
         a misplaced decimal point, not a real stone.
      4. Cast 'cut', 'color', 'clarity' to ordered categorical dtypes, since
         they have a natural quality ordering (useful for Part 2 encoding).
    """
    n0 = len(df)

    df = df.drop_duplicates()
    n1 = len(df)
    print(f"[clean] dropped {n0 - n1} duplicate rows")

    zero_dims = (df["x"] == 0) | (df["y"] == 0) | (df["z"] == 0)
    df = df[~zero_dims]
    n2 = len(df)
    print(f"[clean] dropped {n1 - n2} rows with zero x/y/z")

    y_cap = df["y"].quantile(0.99) * 3
    z_cap = df["z"].quantile(0.99) * 3
    outliers = (df["y"] > y_cap) | (df["z"] > z_cap)
    df = df[~outliers]
    n3 = len(df)
    print(f"[clean] dropped {n2 - n3} rows with extreme y/z outliers")

    cut_order = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
    color_order = ["J", "I", "H", "G", "F", "E", "D"]  # J worst -> D best
    clarity_order = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

    df["cut"] = pd.Categorical(df["cut"], categories=cut_order, ordered=True)
    df["color"] = pd.Categorical(df["color"], categories=color_order, ordered=True)
    df["clarity"] = pd.Categorical(df["clarity"], categories=clarity_order, ordered=True)

    df = df.reset_index(drop=True)
    print(f"[clean] final shape: {df.shape}")
    return df


def summarize(df):
    print("\n[summary] numeric description:")
    print(df.describe().round(2))

    print("\n[summary] categorical value counts:")
    for col in ["cut", "color", "clarity"]:
        print(f"\n{col}:")
        print(df[col].value_counts().sort_index())

    print("\n[summary] correlation with price (numeric features):")
    numeric_cols = ["carat", "depth", "table", "price", "x", "y", "z"]
    corr = df[numeric_cols].corr()["price"].sort_values(ascending=False)
    print(corr.round(3))


def make_plots(df):
    # 1. Price distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["price"], bins=60, kde=True, color="#3b6ea5")
    plt.title("Distribution of Diamond Price")
    plt.xlabel("Price (USD)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/price_distribution.png", dpi=150)
    plt.close()

    # 2. Carat vs price scatter, colored by cut
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df.sample(min(5000, len(df)), random_state=42),
        x="carat", y="price", hue="cut", alpha=0.5, palette="viridis", s=15
    )
    plt.title("Carat vs Price by Cut Quality")
    plt.xlabel("Carat")
    plt.ylabel("Price (USD)")
    plt.legend(title="Cut", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/carat_vs_price_by_cut.png", dpi=150)
    plt.close()

    # 3. Correlation heatmap
    numeric_cols = ["carat", "depth", "table", "price", "x", "y", "z"]
    plt.figure(figsize=(7, 6))
    sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", dpi=150)
    plt.close()

    # 4. Average price by categorical quality features
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col, order in zip(
        axes,
        ["cut", "color", "clarity"],
        [df["cut"].cat.categories, df["color"].cat.categories, df["clarity"].cat.categories],
    ):
        means = df.groupby(col, observed=True)["price"].mean().reindex(order)
        sns.barplot(x=means.index.astype(str), y=means.values, ax=ax, color="#6a9fb5")
        ax.set_title(f"Mean Price by {col.capitalize()}")
        ax.set_ylabel("Mean Price (USD)")
        ax.set_xlabel(col.capitalize())
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/mean_price_by_quality.png", dpi=150)
    plt.close()

    # 5. Boxplot: price by cut (shows spread, not just mean)
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="cut", y="price", order=df["cut"].cat.categories, color="#a5c8e1")
    plt.title("Price Spread by Cut Quality")
    plt.xlabel("Cut")
    plt.ylabel("Price (USD)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/price_boxplot_by_cut.png", dpi=150)
    plt.close()

    print(f"\n[plots] saved 5 plots to {PLOTS_DIR}/")


def main():
    df_raw = load_raw()
    df_clean = clean(df_raw)
    summarize(df_clean)
    make_plots(df_clean)
    out_path = f"{CLEAN_DIR}/diamonds_clean.csv"
    df_clean.to_csv(out_path, index=False)
    print(f"\n[save] cleaned dataset written to {out_path}")


if __name__ == "__main__":
    main()
