"""
Interactive House Price Predictor Web App & REST API
===================================================
Serves a local web UI and JSON `/predict` endpoint using the trained
Multiple Linear Regression (RFE + Backward Elimination) model.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from housing_price_predictor import (
    TrainedHousingModel,
    format_model_equation,
    load_data,
    predict_house_price,
    preprocess_data,
    select_features_rfe_and_backward_elimination,
)
import statsmodels.api as sm


def train_model_for_serving(csv_path: str = "Housing.csv") -> TrainedHousingModel:
    """Train the finalized OLS model without regenerating EDA plots."""
    df = load_data(csv_path)
    df_train, df_test, scaler = preprocess_data(df)
    y_train = df_train["price"]
    X_train = df_train.drop(columns=["price"])

    ols_model, selected_features = select_features_rfe_and_backward_elimination(
        X_train, y_train, n_rfe_features=10
    )

    from housing_price_predictor import evaluate_and_plot_test

    metrics_scaled, metrics_currency = evaluate_and_plot_test(
        ols_model, df_test, selected_features, scaler
    )
    return TrainedHousingModel(
        ols_model=ols_model,
        scaler=scaler,
        selected_features=selected_features,
        all_feature_columns=list(X_train.columns),
        metrics_scaled=metrics_scaled,
        metrics_currency=metrics_currency,
    )


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>House Price Predictor</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --border: #334155;
      --success: #22c55e;
    }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; padding: 2rem 1rem; background: var(--bg); color: var(--text); }
    .container { max-width: 900px; margin: 0 auto; }
    h1 { margin: 0 0 0.5rem; font-size: 1.9rem; }
    .subtitle { color: var(--muted); margin-bottom: 1.5rem; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1rem; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 0.35rem; }
    input, select {
      width: 100%; padding: 0.55rem 0.7rem; border-radius: 8px;
      border: 1px solid var(--border); background: #0f172a; color: var(--text);
      font-size: 0.95rem;
    }
    button {
      margin-top: 1.25rem; width: 100%; padding: 0.8rem; border: none; border-radius: 8px;
      background: var(--accent); color: #0f172a; font-weight: 700; font-size: 1rem; cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    .result-box {
      display: none; margin-top: 1.25rem; padding: 1.2rem; border-radius: 10px;
      background: rgba(34, 197, 94, 0.1); border: 1px solid var(--success); text-align: center;
    }
    .price-value { font-size: 2rem; font-weight: 800; color: var(--success); margin-top: 0.25rem; }
    .eq { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem; color: var(--accent); word-break: break-word; }
    .metrics { display: flex; gap: 1.5rem; flex-wrap: wrap; color: var(--muted); font-size: 0.9rem; margin-top: 0.75rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Housing Price Predictor</h1>
    <p class="subtitle">Multiple Linear Regression with RFE &amp; Backward Elimination (OLS)</p>

    <div class="card">
      <form id="predictForm">
        <div class="grid">
          <div><label for="area">Area (sq. ft.)</label><input type="number" id="area" value="7420" min="500" required /></div>
          <div><label for="bedrooms">Bedrooms</label><input type="number" id="bedrooms" value="4" min="1" max="10" required /></div>
          <div><label for="bathrooms">Bathrooms</label><input type="number" id="bathrooms" value="2" min="1" max="10" required /></div>
          <div><label for="stories">Stories</label><input type="number" id="stories" value="3" min="1" max="10" required /></div>
          <div><label for="parking">Parking Slots</label><input type="number" id="parking" value="2" min="0" max="10" required /></div>
          <div><label for="mainroad">Main Road</label><select id="mainroad"><option value="yes" selected>Yes</option><option value="no">No</option></select></div>
          <div><label for="guestroom">Guest Room</label><select id="guestroom"><option value="yes">Yes</option><option value="no" selected>No</option></select></div>
          <div><label for="basement">Basement</label><select id="basement"><option value="yes">Yes</option><option value="no" selected>No</option></select></div>
          <div><label for="hotwaterheating">Hot Water Heating</label><select id="hotwaterheating"><option value="yes">Yes</option><option value="no" selected>No</option></select></div>
          <div><label for="airconditioning">Air Conditioning</label><select id="airconditioning"><option value="yes" selected>Yes</option><option value="no">No</option></select></div>
          <div><label for="prefarea">Preferred Area</label><select id="prefarea"><option value="yes" selected>Yes</option><option value="no">No</option></select></div>
          <div>
            <label for="furnishingstatus">Furnishing Status</label>
            <select id="furnishingstatus">
              <option value="furnished" selected>Furnished</option>
              <option value="semi-furnished">Semi-Furnished</option>
              <option value="unfurnished">Unfurnished</option>
            </select>
          </div>
        </div>
        <button type="submit">Calculate Estimated Price</button>
      </form>
      <div class="result-box" id="resultBox">
        <div>Estimated Market Valuation</div>
        <div class="price-value" id="priceValue"></div>
      </div>
    </div>

    <div class="card">
      <strong>Final Regression Equation (Original Currency)</strong>
      <p class="eq">__ORIG_EQ__</p>
      <div class="metrics">
        <span>Test R²: <strong>__R2__</strong></span>
        <span>Test MAE: <strong>__MAE__</strong></span>
        <span>Test RMSE: <strong>__RMSE__</strong></span>
      </div>
    </div>
  </div>

  <script>
    document.getElementById("predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        area: Number(document.getElementById("area").value),
        bedrooms: Number(document.getElementById("bedrooms").value),
        bathrooms: Number(document.getElementById("bathrooms").value),
        stories: Number(document.getElementById("stories").value),
        parking: Number(document.getElementById("parking").value),
        mainroad: document.getElementById("mainroad").value,
        guestroom: document.getElementById("guestroom").value,
        basement: document.getElementById("basement").value,
        hotwaterheating: document.getElementById("hotwaterheating").value,
        airconditioning: document.getElementById("airconditioning").value,
        prefarea: document.getElementById("prefarea").value,
        furnishingstatus: document.getElementById("furnishingstatus").value,
      };
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      document.getElementById("priceValue").textContent =
        Number(data.predicted_price).toLocaleString(undefined, { maximumFractionDigits: 2 });
      document.getElementById("resultBox").style.display = "block";
    });
  </script>
</body>
</html>
"""


def make_handler(trained_model: TrainedHousingModel, html_page: str):
    class PredictorHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                body = html_page.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "Not Found")

        def do_POST(self) -> None:
            if self.path != "/predict":
                self.send_error(404, "Not Found")
                return
            length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(length)
            try:
                data: dict[str, Any] = json.loads(raw_body.decode("utf-8"))
                price = predict_house_price(
                    trained_model,
                    area=float(data["area"]),
                    bedrooms=int(data.get("bedrooms", 3)),
                    bathrooms=int(data["bathrooms"]),
                    stories=int(data["stories"]),
                    mainroad=str(data.get("mainroad", "yes")),
                    guestroom=str(data.get("guestroom", "no")),
                    basement=str(data.get("basement", "no")),
                    hotwaterheating=str(data.get("hotwaterheating", "no")),
                    airconditioning=str(data.get("airconditioning", "no")),
                    parking=int(data.get("parking", 0)),
                    prefarea=str(data.get("prefarea", "no")),
                    furnishingstatus=str(data.get("furnishingstatus", "furnished")),
                )
                resp = json.dumps({"predicted_price": round(price, 2)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except Exception as exc:
                err = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return PredictorHandler


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    trained_model = train_model_for_serving()
    _, orig_eq = format_model_equation(
        trained_model.ols_model, trained_model.selected_features, trained_model.scaler
    )
    html_page = (
        HTML_TEMPLATE.replace("__ORIG_EQ__", orig_eq)
        .replace("__R2__", f"{trained_model.metrics_currency['R2']:.4f}")
        .replace("__MAE__", f"{trained_model.metrics_currency['MAE']:,.2f}")
        .replace("__RMSE__", f"{trained_model.metrics_currency['RMSE']:,.2f}")
    )
    server = HTTPServer(("127.0.0.1", port), make_handler(trained_model, html_page))
    print(f"House Price Predictor deployed at http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
