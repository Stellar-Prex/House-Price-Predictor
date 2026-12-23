"""
Housing Price Prediction Pipeline
=================================
Supervised continuous regression using Multiple Linear Regression,
Recursive Feature Elimination (RFE), Backward Elimination (p-value pruning),
and Variance Inflation Factor (VIF) multicollinearity checks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor


BINARY_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
NUMERIC_SCALE_COLS = ["area", "bedrooms", "bathrooms", "stories", "parking", "price"]


@dataclass
class TrainedHousingModel:
    """Container for the trained OLS model, scaler, and selected features."""

    ols_model: Any
    scaler: MinMaxScaler
    selected_features: list[str]
    all_feature_columns: list[str]
    metrics_scaled: dict[str, float]
    metrics_currency: dict[str, float]


def load_data(csv_path: str = "Housing.csv") -> pd.DataFrame:
    """Load the housing dataset from CSV."""
    return pd.read_csv(csv_path)


def run_eda(df: pd.DataFrame, plot_dir: str = "plots") -> None:
    """Perform Exploratory Data Analysis and save diagnostic visualizations."""
    os.makedirs(plot_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="viridis")

    print("=== Dataset Shape ===")
    print(df.shape)
    print("\n=== Missing Values ===")
    print(df.isnull().sum())
    print("\n=== Duplicate Rows ===")
    print(df.duplicated().sum())
    print("\n=== Numeric Summary ===")
    print(df.describe().T)

    # 1. Price distribution & numeric pairplot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df["price"], kde=True, ax=axes[0], color="teal")
    axes[0].set_title("Distribution of House Prices")
    axes[0].set_xlabel("Price")

    sns.scatterplot(data=df, x="area", y="price", hue="airconditioning", ax=axes[1])
    axes[1].set_title("Price vs. Area (by Air Conditioning)")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "eda_price_area.png"), dpi=150)
    plt.close(fig)

    # 2. Categorical amenities vs price
    cat_cols = BINARY_COLS + ["furnishingstatus"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for idx, col in enumerate(cat_cols):
        ax = axes.flat[idx]
        sns.boxplot(data=df, x=col, y="price", ax=ax)
        ax.set_title(f"Price by {col}")
        ax.tick_params(axis="x", rotation=15)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "eda_categorical_boxplots.png"), dpi=150)
    plt.close(fig)

    # 3. Correlation heatmap (after temporary numeric encoding)
    df_corr = df.copy()
    for col in BINARY_COLS:
        df_corr[col] = df_corr[col].map({"yes": 1, "no": 0})
    df_corr = pd.get_dummies(df_corr, columns=["furnishingstatus"], drop_first=True, dtype=int)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(df_corr.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "eda_correlation_heatmap.png"), dpi=150)
    plt.close(fig)


def preprocess_data(
    df: pd.DataFrame, test_size: float = 0.3, random_state: int = 100
) -> tuple[pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    """Encode categorical features, split train/test, and apply MinMaxScaler."""
    df_proc = df.copy()

    # Binary yes/no -> 1/0
    for col in BINARY_COLS:
        df_proc[col] = df_proc[col].map({"yes": 1, "no": 0}).astype(int)

    # One-hot encode furnishingstatus (drop_first=True drops 'furnished')
    furnishing_dummies = pd.get_dummies(
        df_proc["furnishingstatus"], drop_first=True, dtype=int
    )
    df_proc = pd.concat([df_proc.drop(columns=["furnishingstatus"]), furnishing_dummies], axis=1)

    # Train/test split before scaling to prevent data leakage
    df_train, df_test = train_test_split(
        df_proc, test_size=test_size, random_state=random_state
    )
    df_train = df_train.copy()
    df_test = df_test.copy()

    scaler = MinMaxScaler()
    df_train[NUMERIC_SCALE_COLS] = scaler.fit_transform(df_train[NUMERIC_SCALE_COLS])
    df_test[NUMERIC_SCALE_COLS] = scaler.transform(df_test[NUMERIC_SCALE_COLS])

    return df_train, df_test, scaler


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor for each feature (excluding constant)."""
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X.columns
    vif_data["VIF"] = [
        variance_inflation_factor(X.values, i) for i in range(X.shape[1])
    ]
    return vif_data.sort_values(by="VIF", ascending=False).reset_index(drop=True)


def select_features_rfe_and_backward_elimination(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_rfe_features: int = 10,
    p_threshold: float = 0.05,
    vif_threshold: float = 5.0,
) -> tuple[Any, list[str]]:
    """Run RFE followed by iterative Backward Elimination (p-value & VIF pruning)."""
    lr = LinearRegression()
    rfe = RFE(estimator=lr, n_features_to_select=n_rfe_features)
    rfe.fit(X_train, y_train)

    rfe_cols = list(X_train.columns[rfe.support_])
    print(f"\n=== RFE Selected ({n_rfe_features}) Features ===")
    print(rfe_cols)
    dropped_rfe = list(X_train.columns[~rfe.support_])
    print(f"RFE Dropped: {dropped_rfe}")

    current_cols = rfe_cols.copy()
    step = 1
    while True:
        X_const = sm.add_constant(X_train[current_cols])
        ols_model = sm.OLS(y_train, X_const).fit()
        pvals = ols_model.pvalues.drop("const")
        vif_df = compute_vif(X_train[current_cols])

        max_pval = pvals.max()
        max_pval_feat = pvals.idxmax()
        max_vif = vif_df["VIF"].iloc[0]
        max_vif_feat = vif_df["Feature"].iloc[0]

        print(
            f"\n[Backward Elimination Step {step}] "
            f"R2={ols_model.rsquared:.4f}, Adj_R2={ols_model.rsquared_adj:.4f} | "
            f"Max p-val: {max_pval_feat} ({max_pval:.4f}) | "
            f"Max VIF: {max_vif_feat} ({max_vif:.2f})"
        )

        if max_pval > p_threshold:
            print(f"  -> Dropping '{max_pval_feat}' (p-value {max_pval:.4f} > {p_threshold})")
            current_cols.remove(max_pval_feat)
            step += 1
        elif max_vif > vif_threshold:
            print(f"  -> Dropping '{max_vif_feat}' (VIF {max_vif:.2f} > {vif_threshold})")
            current_cols.remove(max_vif_feat)
            step += 1
        else:
            print("  -> All remaining features satisfy p <= 0.05 and VIF <= 5.0.")
            break

    print("\n=== Final OLS Summary ===")
    print(ols_model.summary())
    print("\n=== Final VIF Table ===")
    print(compute_vif(X_train[current_cols]))
    return ols_model, current_cols


def plot_residual_diagnostics(
    y_train: pd.Series, y_train_pred: pd.Series, plot_dir: str = "plots"
) -> None:
    """Plot residual distribution and residuals vs fitted values."""
    os.makedirs(plot_dir, exist_ok=True)
    residuals = y_train - y_train_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(residuals, kde=True, bins=25, ax=axes[0], color="slateblue")
    axes[0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[0].set_title("Residual Error Distribution (Train)")
    axes[0].set_xlabel("Residual (y_train - y_train_pred)")

    sns.scatterplot(x=y_train_pred, y=residuals, ax=axes[1], alpha=0.7)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Residuals vs. Fitted Values (Train)")
    axes[1].set_xlabel("Fitted Values (Scaled Price)")
    axes[1].set_ylabel("Residuals")

    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "residual_diagnostics.png"), dpi=150)
    plt.close(fig)


def inverse_scale_price(scaled_prices: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """Inverse-transform scaled price values back to original currency units."""
    price_idx = NUMERIC_SCALE_COLS.index("price")
    dummy = np.zeros((len(scaled_prices), len(NUMERIC_SCALE_COLS)))
    dummy[:, price_idx] = scaled_prices
    return scaler.inverse_transform(dummy)[:, price_idx]


def evaluate_and_plot_test(
    ols_model: Any,
    df_test: pd.DataFrame,
    selected_features: list[str],
    scaler: MinMaxScaler,
    plot_dir: str = "plots",
) -> tuple[dict[str, float], dict[str, float]]:
    """Evaluate final model on unseen test set and plot actual vs predicted."""
    os.makedirs(plot_dir, exist_ok=True)
    y_test = df_test["price"]
    X_test_const = sm.add_constant(df_test[selected_features], has_constant="add")
    y_test_pred = ols_model.predict(X_test_const)

    metrics_scaled = {
        "R2": float(r2_score(y_test, y_test_pred)),
        "MAE": float(mean_absolute_error(y_test, y_test_pred)),
        "MSE": float(mean_squared_error(y_test, y_test_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
    }

    y_test_orig = inverse_scale_price(y_test.to_numpy(), scaler)
    y_pred_orig = inverse_scale_price(y_test_pred.to_numpy(), scaler)

    metrics_currency = {
        "R2": float(r2_score(y_test_orig, y_pred_orig)),
        "MAE": float(mean_absolute_error(y_test_orig, y_pred_orig)),
        "MSE": float(mean_squared_error(y_test_orig, y_pred_orig)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))),
    }

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(x=y_test_orig, y=y_pred_orig, alpha=0.75, ax=ax)
    lims = [min(y_test_orig.min(), y_pred_orig.min()), max(y_test_orig.max(), y_pred_orig.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit (y = x)")
    ax.set_title("Actual vs. Predicted House Prices (Test Set)")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "actual_vs_predicted.png"), dpi=150)
    plt.close(fig)

    return metrics_scaled, metrics_currency


def format_model_equation(
    ols_model: Any, selected_features: list[str], scaler: MinMaxScaler
) -> tuple[str, str]:
    """Return explicit linear equations in both scaled and original currency units."""
    params = ols_model.params
    scaled_terms = [f"{params['const']:.4f}"]
    for feat in selected_features:
        coef = params[feat]
        sign = "+" if coef >= 0 else "-"
        scaled_terms.append(f" {sign} {abs(coef):.4f}*{feat}")
    scaled_eq = "Price_scaled = " + "".join(scaled_terms)

    # Convert scaled coefficients back to original currency units
    price_idx = NUMERIC_SCALE_COLS.index("price")
    price_min = scaler.data_min_[price_idx]
    price_range = scaler.data_range_[price_idx]

    intercept_orig = price_min + price_range * params["const"]
    orig_terms = []
    for feat in selected_features:
        coef = params[feat]
        if feat in NUMERIC_SCALE_COLS:
            f_idx = NUMERIC_SCALE_COLS.index(feat)
            f_min = scaler.data_min_[f_idx]
            f_range = scaler.data_range_[f_idx]
            w_orig = (price_range * coef) / f_range
            intercept_orig -= w_orig * f_min
        else:
            w_orig = price_range * coef
        sign = "+" if w_orig >= 0 else "-"
        orig_terms.append(f" {sign} {abs(w_orig):,.2f}*{feat}")

    orig_eq = f"Price = {intercept_orig:,.2f}" + "".join(orig_terms)
    return scaled_eq, orig_eq


def predict_house_price(
    trained_model: TrainedHousingModel,
    area: float,
    bedrooms: int,
    bathrooms: int,
    stories: int,
    mainroad: str = "yes",
    guestroom: str = "no",
    basement: str = "no",
    hotwaterheating: str = "no",
    airconditioning: str = "no",
    parking: int = 0,
    prefarea: str = "no",
    furnishingstatus: str = "furnished",
) -> float:
    """Predict house price in original currency units from raw property attributes."""
    raw_row = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": 1 if mainroad.strip().lower() == "yes" else 0,
        "guestroom": 1 if guestroom.strip().lower() == "yes" else 0,
        "basement": 1 if basement.strip().lower() == "yes" else 0,
        "hotwaterheating": 1 if hotwaterheating.strip().lower() == "yes" else 0,
        "airconditioning": 1 if airconditioning.strip().lower() == "yes" else 0,
        "parking": parking,
        "prefarea": 1 if prefarea.strip().lower() == "yes" else 0,
        "semi-furnished": 1 if furnishingstatus.strip().lower() == "semi-furnished" else 0,
        "unfurnished": 1 if furnishingstatus.strip().lower() == "unfurnished" else 0,
        "price": 0.0,  # placeholder for scaler transform
    }
    input_df = pd.DataFrame([raw_row])
    input_df[NUMERIC_SCALE_COLS] = trained_model.scaler.transform(
        input_df[NUMERIC_SCALE_COLS]
    )

    X_input = sm.add_constant(
        input_df[trained_model.selected_features], has_constant="add"
    )
    scaled_pred = float(trained_model.ols_model.predict(X_input).iloc[0])
    return float(inverse_scale_price(np.array([scaled_pred]), trained_model.scaler)[0])


def run_pipeline(csv_path: str = "Housing.csv", plot_dir: str = "plots") -> TrainedHousingModel:
    """Execute the full Housing Price Prediction pipeline end-to-end."""
    df = load_data(csv_path)
    run_eda(df, plot_dir=plot_dir)

    df_train, df_test, scaler = preprocess_data(df)
    y_train = df_train["price"]
    X_train = df_train.drop(columns=["price"])

    ols_model, selected_features = select_features_rfe_and_backward_elimination(
        X_train, y_train, n_rfe_features=10
    )

    # Residual diagnostics on train
    X_train_const = sm.add_constant(X_train[selected_features], has_constant="add")
    y_train_pred = ols_model.predict(X_train_const)
    plot_residual_diagnostics(y_train, y_train_pred, plot_dir=plot_dir)

    # Test evaluation
    metrics_scaled, metrics_currency = evaluate_and_plot_test(
        ols_model, df_test, selected_features, scaler, plot_dir=plot_dir
    )

    print("\n=== Test Metrics (Scaled) ===")
    for k, v in metrics_scaled.items():
        print(f"  {k}: {v:.4f}")

    print("\n=== Test Metrics (Original Currency) ===")
    for k, v in metrics_currency.items():
        print(f"  {k}: {v:,.2f}" if k != "R2" else f"  {k}: {v:.4f}")

    scaled_eq, orig_eq = format_model_equation(ols_model, selected_features, scaler)
    print("\n=== Final Model Equation (Scaled) ===")
    print(scaled_eq)
    print("\n=== Final Model Equation (Original Currency) ===")
    print(orig_eq)

    return TrainedHousingModel(
        ols_model=ols_model,
        scaler=scaler,
        selected_features=selected_features,
        all_feature_columns=list(X_train.columns),
        metrics_scaled=metrics_scaled,
        metrics_currency=metrics_currency,
    )


if __name__ == "__main__":
    model = run_pipeline()
    sample_price = predict_house_price(
        model,
        area=7420,
        bedrooms=4,
        bathrooms=2,
        stories=3,
        mainroad="yes",
        guestroom="no",
        basement="no",
        hotwaterheating="no",
        airconditioning="yes",
        parking=2,
        prefarea="yes",
        furnishingstatus="furnished",
    )
    print(f"\n=== Sample Prediction (Row 1: actual=13,300,000) ===")
    print(f"Estimated Price: {sample_price:,.2f}")
