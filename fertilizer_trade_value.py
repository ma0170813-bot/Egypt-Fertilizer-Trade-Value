"""
Predicting Egypt's fertilizer trade value from FAOSTAT product data.

Reproduces every number reported in the paper:
    python fertilizer_trade_value.py
    python fertilizer_trade_value.py --csv data/egy_faostat_fertilizers_by_product.csv

Outputs: the console report, fig1_trade_series.png, fig2_actual_vs_predicted.png
and best_model.joblib.
"""

import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ELEMENTS = [
    "Production",
    "Agricultural Use",
    "Import quantity",
    "Import value",
    "Export quantity",
    "Export value",
]


def load_and_prepare(path):
    """Read the FAOSTAT file and build the modelling table."""
    raw = pd.read_csv(path)
    print(f"Original file: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    print(f"Products: {raw['Item'].nunique()}  Years: {raw['Year'].min()}-{raw['Year'].max()}"
          f" ({raw['Year'].nunique()} years)  Elements: {raw['Element'].nunique()}")
    print(f"Missing values: {int(raw.isna().sum().sum())}  Duplicate rows: {int(raw.duplicated().sum())}")

    df = raw.copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df.dropna(subset=["Year", "Item", "Element", "Value"])
    df = df[df["Value"] >= 0]

    pivot = df.pivot_table(index=["Year", "Item"], columns="Element", values="Value", aggfunc="first")
    print(f"Year-product rows after pivoting: {len(pivot):,}")

    def block(quantity_col, value_col, label):
        part = pivot[[quantity_col, value_col]].dropna()
        part = part.rename(columns={quantity_col: "Quantity", value_col: "Trade_Value"}).reset_index()
        part["Trade_Type"] = label
        return part

    imports = block("Import quantity", "Import value", "Import")
    exports = block("Export quantity", "Export value", "Export")

    data = pd.concat([imports, exports], ignore_index=True).drop_duplicates()
    data = data[["Year", "Item", "Trade_Type", "Quantity", "Trade_Value"]]
    print(f"Modelling rows with a matched quantity and value: {len(data):,}"
          f" ({int((data['Trade_Type'] == 'Import').sum())} import,"
          f" {int((data['Trade_Type'] == 'Export').sum())} export)")
    print(f"Products in the import rows / export rows: "
          f"{imports['Item'].nunique()} / {exports['Item'].nunique()}")
    return raw, data


def build_pipeline(model):
    numeric_features = ["Year", "Quantity"]
    categorical_features = ["Item", "Trade_Type"]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def score(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=os.path.join("data", "egy_faostat_fertilizers_by_product.csv"),
                        help="path to the FAOSTAT fertilizers-by-product CSV")
    parser.add_argument("--outdir", default="outputs", help="where figures and the model are written")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    raw, data = load_and_prepare(args.csv)

    train = data[data["Year"] < 2022]
    test = data[data["Year"] >= 2022]
    print(f"Split: {len(train)} train rows, {len(test)} test rows")
    print("Test rows by year: " + ", ".join(
        f"{int(y)}: {int(n)}" for y, n in test.groupby("Year").size().items()))

    features = ["Year", "Item", "Trade_Type", "Quantity"]
    target = "Trade_Value"
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    models = {
        "Linear Regression": build_pipeline(LinearRegression()),
        "Decision Tree (max_depth=5)": build_pipeline(DecisionTreeRegressor(max_depth=5, random_state=42)),
    }

    results, predictions = {}, {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        pred = np.maximum(pipeline.predict(X_test), 0)
        predictions[name] = pred
        results[name] = score(y_test, pred)

    baseline_value = float(y_train.mean())
    baseline_pred = np.full(len(y_test), baseline_value)
    predictions["Training-mean baseline"] = baseline_pred
    results["Training-mean baseline"] = score(y_test, baseline_pred)
    print(f"Training-mean baseline value: {baseline_value:,.2f} thousand USD")

    encoded = models["Decision Tree (max_depth=5)"].named_steps["preprocessor"].get_feature_names_out()
    print(f"Encoded features: {len(encoded)}")

    print("\nTable 3. Accuracy on the test rows")
    print(f"{'Model':32s}{'MAE':>14s}{'RMSE':>14s}{'R2':>10s}")
    for name, m in results.items():
        print(f"{name:32s}{m['MAE']:>14,.2f}{m['RMSE']:>14,.2f}{m['R2']:>10.4f}")

    best_name = min(models, key=lambda n: results[n]["MAE"])
    best = models[best_name]
    best_pred = predictions[best_name]
    print(f"\nBest model by lowest MAE: {best_name}")

    abs_err = np.abs(y_test.to_numpy() - best_pred)
    median_ae = float(np.median(abs_err))
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.where(y_test.to_numpy() != 0, abs_err / np.abs(y_test.to_numpy()), np.nan)
    print(f"Median absolute error: {median_ae:,.2f} thousand USD")
    print(f"Median absolute percentage error: {np.nanmedian(mape) * 100:.1f}%")

    test_out = test.copy()
    test_out["prediction"] = best_pred
    test_out["abs_error"] = abs_err
    print("\nTable 4. Errors of the best model by trade direction and by year")
    print(f"{'Group':18s}{'Rows':>6s}{'Mean AE':>14s}{'Median AE':>14s}{'Largest AE':>16s}")
    for label, part in [("Export rows", test_out[test_out.Trade_Type == "Export"]),
                        ("Import rows", test_out[test_out.Trade_Type == "Import"])] + \
                       [(str(int(y)), test_out[test_out.Year == y]) for y in sorted(test_out.Year.unique())]:
        print(f"{label:18s}{len(part):>6d}{part.abs_error.mean():>14,.2f}"
              f"{part.abs_error.median():>14,.2f}{part.abs_error.max():>16,.2f}")

    worst = test_out.nlargest(5, "abs_error")
    print(f"Five worst rows share of total absolute error: {worst.abs_error.sum() / test_out.abs_error.sum() * 100:.1f}%")
    top = test_out.loc[test_out.abs_error.idxmax()]
    print(f"Largest miss: {int(top.Year)} {top.Item} {top.Trade_Type} "
          f"actual {top.Trade_Value:,.2f} predicted {top.prediction:,.2f}")

    tree = models["Decision Tree (max_depth=5)"].named_steps["model"]
    order = np.argsort(tree.feature_importances_)[::-1]
    print("\nTable 5. Decision Tree feature importances")
    for i in order[:6]:
        print(f"  {encoded[i]:40s}{tree.feature_importances_[i]:.4f}")
    print(f"  {'Remaining features':40s}{tree.feature_importances_[order[6:]].sum():.4f}")

    bands = np.unique(np.round(best_pred, 2))
    print(f"\nDistinct predictions from the best model: {len(bands)}"
          f" (min {best_pred.min():,.2f}, max {best_pred.max():,.2f})")
    lr_pred = predictions["Linear Regression"]
    print(f"Distinct predictions from Linear Regression: {len(np.unique(np.round(lr_pred, 2)))}"
          f" (median absolute error {np.median(np.abs(y_test.to_numpy() - lr_pred)):,.2f})")
    print(f"Test rows under 1,000 thousand USD: {int((y_test < 1000).sum())},"
          f" under 100: {int((y_test < 100).sum())}")

    export_total = test_out[test_out.Trade_Type == "Export"].Trade_Value.sum()
    import_total = test_out[test_out.Trade_Type == "Import"].Trade_Value.sum()
    print(f"Export share of the test values: {export_total / (export_total + import_total) * 100:.1f}%")

    joblib.dump(best, os.path.join(args.outdir, "best_model.joblib"))
    print(f"Saved {best_name} to {os.path.join(args.outdir, 'best_model.joblib')}")

    plot_series(raw, args.outdir)
    plot_predictions(y_test.to_numpy(), best_pred, args.outdir)


def plot_series(raw, outdir):
    """Figure 1: total trade value by year and the eight largest import products."""
    df = raw.copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    df = df[df["Value"] >= 0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for element, label, colour in [("Export value", "Export value", "#1f5fa8"),
                                   ("Import value", "Import value", "#c0392b")]:
        series = df[df["Element"] == element].groupby("Year")["Value"].sum()
        axes[0].plot(series.index, series.values, marker="o", ms=3, label=label, color=colour)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Trade value (thousand USD, log scale)")
    axes[0].set_title("(a) Total fertilizer trade value by year")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.3)

    imports = df[df["Element"] == "Import value"].groupby("Item")["Value"].sum().nlargest(8)[::-1]
    axes[1].barh(imports.index, imports.values, color="#1f5fa8")
    axes[1].set_xlabel("Total import value 2002-2024 (thousand USD)")
    axes[1].set_title("(b) Eight largest import products")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig1_trade_series.png"), dpi=200)
    plt.close(fig)


def plot_predictions(y_true, y_pred, outdir):
    """Figure 2: actual against predicted value, linear and log scales."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, logscale, title in [(axes[0], False, "(a) Linear scale"), (axes[1], True, "(b) Log scales")]:
        ax.scatter(y_true, y_pred, s=18, alpha=0.7, color="#1f5fa8", edgecolor="none")
        high = max(y_true.max(), y_pred.max()) * 1.1
        ax.plot([0, high], [0, high], "--", color="#555555", lw=1, label="perfect prediction")
        if logscale:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlabel("Actual trade value (thousand USD)")
        ax.set_ylabel("Predicted trade value (thousand USD)")
        ax.set_title(title)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig2_actual_vs_predicted.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
