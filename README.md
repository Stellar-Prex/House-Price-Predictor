<h1 align="center">Team Analytics Avengers</h1>

# Housing Price Predictor

Supervised continuous regression pipeline using **Multiple Linear Regression**, **Recursive Feature Elimination (RFE)**, **Backward Elimination (p-value pruning)**, and **Variance Inflation Factor (VIF)** checks to predict residential property prices.

## Project Structure
- `Housing.csv`: 545-row, 13-column housing dataset.
- `housing_price_predictor.py`: End-to-end training, evaluation, diagnostics, and `predict_house_price` utility.
- `House_Price_Prediction.ipynb`: Step-by-step Jupyter Notebook covering EDA, preprocessing, RFE, Backward Elimination, residual analysis, and price calculation.
- `app.py`: Local web UI (`GET /`) and REST API (`POST /predict`, `GET /health`) for interactive price prediction.
- `plots/`: Generated EDA, residual diagnostic, and actual-vs-predicted plots.

## Setup & Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full training & evaluation pipeline
python housing_price_predictor.py

# Start interactive web app & REST API on http://127.0.0.1:8000
python app.py 8000
```
