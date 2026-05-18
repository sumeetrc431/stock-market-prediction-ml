# Stock Market Price Direction Prediction

> Can machine learning predict whether a stock will go up or down tomorrow? I built a full ML pipeline to find out.

---

## The Idea

I've always been curious about whether historical stock price data contains any signal about future movements. This project is my attempt to answer that — using four major US tech stocks (Google, Apple, Microsoft, Amazon) and roughly 40 years of daily trading data.

The goal isn't to build a trading bot. It's to understand what machine learning can and can't do with raw price data, and to build a clean, reproducible data science pipeline along the way.

---

## What I Built

An end-to-end ML pipeline that:

- Pulls historical OHLCV data (Open, High, Low, Close, Volume) via Google Finance
- Engineers meaningful features from raw price data
- Runs feature selection using four different methods to identify what actually matters
- Trains and compares two classifiers — Logistic Regression and Decision Tree
- Tunes hyperparameters properly using cross-validation (not just guessing)
- Applies PCA to see if dimensionality reduction helps
- Runs unsupervised clustering to discover hidden groupings in the data without using labels

---

## The Dataset

| Ticker | Company | History |
|--------|---------|---------|
| GOOG | Alphabet (Google) | From 2004 IPO |
| AAPL | Apple | From 1985 |
| MSFT | Microsoft | From 1986 |
| AMZN | Amazon | From 1997 |

~34,000 rows of daily trading data sourced via the `GOOGLEFINANCE` function in Google Sheets, exported to CSV.

**Target variable:** Will tomorrow's closing price be higher than today's? (`1` = Yes, `0` = No)

---

## Features I Engineered

Raw OHLCV alone isn't that useful. I added:

- **Daily Return** — `(Close − Open) / Open` — how much the price moved intraday
- **MA5** — 5-day moving average of Close — smoothed short-term trend
- **Day of Week** — Monday through Friday encoded as 0–4
- **Ticker identity** — label-encoded so one model handles all four stocks

---

## What I Found

Both models achieved test accuracies of around **60–65%**. That sounds modest, but it's actually meaningful — random guessing would give you 50%, and financial markets are specifically designed to make prediction difficult (the Efficient Market Hypothesis). The key takeaways:

- **Logistic Regression** was the more stable model — consistent accuracy, no overfitting
- **Decision Trees** overfit badly at full depth (near 100% training accuracy, ~55% test) but improved significantly after tuning `max_depth`
- **PCA** with 5–7 components captured 90%+ of the variance and matched full-feature accuracy
- **KMeans / GMM clustering** revealed 3 natural groupings in the data — roughly corresponding to different price magnitude eras across the 40-year history
- The biggest limit isn't the model — it's the features. Price history alone doesn't tell you about earnings, interest rates, or market sentiment

---

## Project Structure

```
📦 stock-market-prediction-ml
 ┣ 📓 ECS784P_CW1_Stock_Prediction.ipynb   # Full pipeline notebook
 ┣ 📄 ECS784P_CW1_Report.docx              # Written analysis and findings
 ┣ 📊 stock_prediction_case_study.csv      # Dataset
 ┗ 📝 README.md
```

---

## Tech Stack

```python
pandas        # data wrangling
numpy         # numerical ops
scikit-learn  # models, feature selection, PCA, clustering, metrics
matplotlib    # visualisations
seaborn       # confusion matrix heatmaps
```

---

## Run It Yourself

```bash
git clone https://github.com/YOUR_USERNAME/stock-market-prediction-ml.git
cd stock-market-prediction-ml

pip install pandas numpy scikit-learn matplotlib seaborn jupyter

jupyter notebook ECS784P_CW1_Stock_Prediction.ipynb
```

Make sure `stock_prediction_case_study.csv` is in the same directory as the notebook.

---

## What I'd Do Next

- Add macroeconomic features — VIX, interest rates, sector indices
- Try walk-forward (rolling window) validation instead of a simple random split
- Train separate models per ticker rather than one joint model
- Experiment with gradient boosting (XGBoost, LightGBM) — they tend to handle tabular financial data better than decision trees

---

## Honest Reflection

Markets are hard to beat. 60–65% accuracy with price-only features is about what the literature suggests you'd get. The real value of this project for me was building a rigorous pipeline — proper train/test separation, cross-validation for hyperparameter tuning, multiple evaluation metrics — rather than chasing a number that looks impressive on paper.
