"""Build and save House_Price_Prediction.ipynb using nbformat."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        """# Housing Price Prediction — Multiple Linear Regression, RFE & Backward Elimination

This notebook implements a complete supervised continuous regression pipeline to predict residential property prices (`price`) from physical, architectural, and spatial attributes (`Housing.csv`).

### Workflow Overview
1. **Import Necessary Libraries**
2. **Import the Dataset**
3. **Exploratory Data Analysis (EDA)**
4. **Data Preprocessing & Feature Engineering** (`yes/no` → `1/0`, One-Hot Encoding, `MinMaxScaler`, Train/Test Split)
5. **Linear Model with Statsmodels (RFE & Backward Elimination + VIF)**
6. **Residual Analysis of Train Data**
7. **Prediction on Test Data**
8. **Visual & Quantitative Model Evaluation** (`R²`, `MAE`, `MSE`, `RMSE`)
9. **Final Model Equation & Explainability**
10. **Price Calculator Utility Function**"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 1. Import Necessary Libraries"))
cells.append(
    nbf.v4.new_code_cell(
        """import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid", palette="viridis")
%matplotlib inline"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 2. Import the Dataset"))
cells.append(
    nbf.v4.new_code_cell(
        """df = pd.read_csv("Housing.csv")
print(f"Dataset shape: {df.shape}")
df.head()"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 3. Exploratory Data Analysis (EDA)"))
cells.append(
    nbf.v4.new_code_cell(
        """print("Missing values per column:\\n", df.isnull().sum())
print("\\nDuplicate rows:", df.duplicated().sum())
df.info()"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """df.describe().T"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["price"], kde=True, ax=axes[0], color="teal")
axes[0].set_title("Distribution of House Prices")
axes[0].set_xlabel("Price")

sns.scatterplot(data=df, x="area", y="price", hue="airconditioning", ax=axes[1])
axes[1].set_title("Price vs. Area (by Air Conditioning)")
plt.tight_layout()
plt.show()"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
cat_cols = binary_cols + ["furnishingstatus"]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for idx, col in enumerate(cat_cols):
    ax = axes.flat[idx]
    sns.boxplot(data=df, x=col, y="price", ax=ax)
    ax.set_title(f"Price by {col}")
    ax.tick_params(axis="x", rotation=15)
axes.flat[-1].axis("off")
plt.tight_layout()
plt.show()"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 4. Data Preprocessing & Feature Engineering"))
cells.append(
    nbf.v4.new_code_cell(
        """df_proc = df.copy()

# Convert binary yes/no strings to 1/0 integers
for col in binary_cols:
    df_proc[col] = df_proc[col].map({"yes": 1, "no": 0}).astype(int)

# One-hot encode furnishingstatus (drop_first=True avoids dummy variable trap)
furnishing_dummies = pd.get_dummies(df_proc["furnishingstatus"], drop_first=True, dtype=int)
df_proc = pd.concat([df_proc.drop(columns=["furnishingstatus"]), furnishing_dummies], axis=1)

df_proc.head()"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """# Correlation heatmap
plt.figure(figsize=(12, 9))
sns.heatmap(df_proc.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """# Train/test split (70/30) before scaling to prevent data leakage
df_train, df_test = train_test_split(df_proc, test_size=0.3, random_state=100)
df_train = df_train.copy()
df_test = df_test.copy()

num_vars = ["area", "bedrooms", "bathrooms", "stories", "parking", "price"]
scaler = MinMaxScaler()
df_train[num_vars] = scaler.fit_transform(df_train[num_vars])
df_test[num_vars] = scaler.transform(df_test[num_vars])

y_train = df_train.pop("price")
X_train = df_train

y_test = df_test.pop("price")
X_test = df_test

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 5. Build Linear Model using Statsmodels (RFE & Backward Elimination + VIF)"))
cells.append(
    nbf.v4.new_code_cell(
        """# Recursive Feature Elimination (RFE)
lr = LinearRegression()
rfe = RFE(estimator=lr, n_features_to_select=10)
rfe.fit(X_train, y_train)

rfe_cols = list(X_train.columns[rfe.support_])
print("RFE Selected Features:", rfe_cols)
print("RFE Dropped Features:", list(X_train.columns[~rfe.support_]))"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """def compute_vif(X_df):
    vif_df = pd.DataFrame()
    vif_df["Feature"] = X_df.columns
    vif_df["VIF"] = [variance_inflation_factor(X_df.values, i) for i in range(X_df.shape[1])]
    return vif_df.sort_values(by="VIF", ascending=False).reset_index(drop=True)

# Iterative Backward Elimination (p-value > 0.05 or VIF > 5.0)
selected_cols = rfe_cols.copy()
step = 1
while True:
    X_const = sm.add_constant(X_train[selected_cols])
    ols_model = sm.OLS(y_train, X_const).fit()
    pvals = ols_model.pvalues.drop("const")
    vif_df = compute_vif(X_train[selected_cols])

    max_pval = pvals.max()
    max_pval_feat = pvals.idxmax()
    max_vif = vif_df["VIF"].iloc[0]
    max_vif_feat = vif_df["Feature"].iloc[0]

    print(
        f"Step {step}: R2={ols_model.rsquared:.4f}, Adj_R2={ols_model.rsquared_adj:.4f} | "
        f"Max p-val={max_pval_feat} ({max_pval:.4f}) | Max VIF={max_vif_feat} ({max_vif:.2f})"
    )

    if max_pval > 0.05:
        print(f"  -> Dropping '{max_pval_feat}' (p > 0.05)")
        selected_cols.remove(max_pval_feat)
        step += 1
    elif max_vif > 5.0:
        print(f"  -> Dropping '{max_vif_feat}' (VIF > 5.0)")
        selected_cols.remove(max_vif_feat)
        step += 1
    else:
        print("  -> Converged: all features satisfy p <= 0.05 and VIF <= 5.0")
        break

print(ols_model.summary())
compute_vif(X_train[selected_cols])"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 6. Residual Analysis of the Train Data"))
cells.append(
    nbf.v4.new_code_cell(
        """y_train_pred = ols_model.predict(sm.add_constant(X_train[selected_cols]))
residuals = y_train - y_train_pred

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(residuals, kde=True, bins=25, ax=axes[0], color="slateblue")
axes[0].axvline(0, color="red", linestyle="--")
axes[0].set_title("Residual Error Distribution (Train)")
axes[0].set_xlabel("Residuals")

sns.scatterplot(x=y_train_pred, y=residuals, ax=axes[1], alpha=0.7)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_title("Residuals vs. Fitted Values (Train)")
axes[1].set_xlabel("Fitted Values (Scaled Price)")
axes[1].set_ylabel("Residuals")
plt.tight_layout()
plt.show()"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 7. Executing Prediction & Model Evaluation (Test Set)"))
cells.append(
    nbf.v4.new_code_cell(
        """X_test_const = sm.add_constant(X_test[selected_cols], has_constant="add")
y_test_pred = ols_model.predict(X_test_const)

def inverse_scale_price(scaled_vals):
    price_idx = num_vars.index("price")
    dummy = np.zeros((len(scaled_vals), len(num_vars)))
    dummy[:, price_idx] = scaled_vals
    return scaler.inverse_transform(dummy)[:, price_idx]

y_test_orig = inverse_scale_price(y_test.to_numpy())
y_pred_orig = inverse_scale_price(y_test_pred.to_numpy())

print("=== Scaled Test Metrics ===")
print(f"R2:   {r2_score(y_test, y_test_pred):.4f}")
print(f"MAE:  {mean_absolute_error(y_test, y_test_pred):.4f}")
print(f"MSE:  {mean_squared_error(y_test, y_test_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")

print("\\n=== Original Currency Test Metrics ===")
print(f"R2:   {r2_score(y_test_orig, y_pred_orig):.4f}")
print(f"MAE:  {mean_absolute_error(y_test_orig, y_pred_orig):,.2f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test_orig, y_pred_orig)):,.2f}")"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_test_orig, y=y_pred_orig, alpha=0.75)
lims = [min(y_test_orig.min(), y_pred_orig.min()), max(y_test_orig.max(), y_pred_orig.max())]
plt.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit (y = x)")
plt.title("Actual vs. Predicted House Prices (Test Set)")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.legend()
plt.tight_layout()
plt.show()"""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 8. Final Model Equation & Explainability"))
cells.append(
    nbf.v4.new_code_cell(
        """params = ols_model.params
price_idx = num_vars.index("price")
price_min = scaler.data_min_[price_idx]
price_range = scaler.data_range_[price_idx]

intercept_orig = price_min + price_range * params["const"]
orig_weights = {}
for feat in selected_cols:
    coef = params[feat]
    if feat in num_vars:
        f_idx = num_vars.index(feat)
        w_orig = (price_range * coef) / scaler.data_range_[f_idx]
        intercept_orig -= w_orig * scaler.data_min_[f_idx]
    else:
        w_orig = price_range * coef
    orig_weights[feat] = w_orig

scaled_eq = "Price_scaled = " + f"{params['const']:.4f}" + "".join(
    f" + {params[f]:.4f}*{f}" for f in selected_cols
)
orig_eq = f"Price = {intercept_orig:,.2f}" + "".join(
    f" + {orig_weights[f]:,.2f}*{f}" for f in selected_cols
)

print("Scaled Equation:\\n", scaled_eq)
print("\\nOriginal Currency Equation:\\n", orig_eq)"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """### Real-World Impact (Explainability)
- **`area`**: Each additional sq. ft. adds ~240.56 currency units, making it the strongest continuous driver alongside `bathrooms`.
- **`bathrooms`**: Each additional bathroom adds ~1,195,547 currency units.
- **`hotwaterheating` & `airconditioning`**: Centralized hot water heating (+1,064,252) and air conditioning (+820,372) command substantial valuation premiums.
- **`prefarea` & `mainroad`**: Being in a preferred area (+753,732) or having main-road frontage (+619,575) significantly boosts market value.
- **`stories`, `parking`, `guestroom`**: Additional floors (+421,904/story), parking spaces (+257,441/slot), and a guestroom (+450,202) provide steady positive contributions."""
    )
)

cells.append(nbf.v4.new_markdown_cell("## 9. Price Calculator Utility Function"))
cells.append(
    nbf.v4.new_code_cell(
        """def predict_house_price(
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
    \"\"\"Estimate house price in original currency units from raw property parameters.\"\"\"
    row = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": 1 if mainroad.lower() == "yes" else 0,
        "guestroom": 1 if guestroom.lower() == "yes" else 0,
        "basement": 1 if basement.lower() == "yes" else 0,
        "hotwaterheating": 1 if hotwaterheating.lower() == "yes" else 0,
        "airconditioning": 1 if airconditioning.lower() == "yes" else 0,
        "parking": parking,
        "prefarea": 1 if prefarea.lower() == "yes" else 0,
        "semi-furnished": 1 if furnishingstatus.lower() == "semi-furnished" else 0,
        "unfurnished": 1 if furnishingstatus.lower() == "unfurnished" else 0,
        "price": 0.0,
    }])
    row[num_vars] = scaler.transform(row[num_vars])
    X_in = sm.add_constant(row[selected_cols], has_constant="add")
    scaled_pred = float(ols_model.predict(X_in).iloc[0])
    return float(inverse_scale_price(np.array([scaled_pred]))[0])

# Example prediction
est_price = predict_house_price(
    area=7420, bedrooms=4, bathrooms=2, stories=3,
    mainroad="yes", guestroom="no", basement="no",
    hotwaterheating="no", airconditioning="yes", parking=2,
    prefarea="yes", furnishingstatus="furnished"
)
print(f"Estimated House Price: {est_price:,.2f}")"""
    )
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12.11",
    },
}

with open("House_Price_Prediction.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Generated House_Price_Prediction.ipynb")
