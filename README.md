# Stock Price Prediction

Can classic machine learning predict whether a stock will close higher tomorrow? This project compares **K-Nearest Neighbours**, a **Decision Tree** and **Logistic Regression** on real daily Google (GOOG) prices from Yahoo Finance (August 2004 to October 2008, 1,047 trading days).

> **Note:** I first built this project as a university course project. The original files were lost, so it was rebuilt in December 2026 with AI coding assistance (Claude). Every result shown comes from actually running the code.


## How it works

1. **Features.** Using only information available at today's close, it computes the last 5 daily returns, the price relative to its 5-day and 20-day moving averages, 10-day volatility, the change in volume and the intraday price range.
2. **Target.** 1 if tomorrow's close is higher than today's, otherwise 0.
3. **Split.** The data is split by time, not at random: the models train on Aug 2004 to Dec 2007 (821 days) and are tested on Dec 2007 to Oct 2008 (206 days). That way no future information leaks into training.
4. **Evaluation.** The script reports accuracy, precision, recall and F1, compares against a "always predict the majority class" baseline, and runs a simple trading check.

## Results (test period: Dec 2007 to Oct 2008)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always "up") | 42.2% | 0.422 | 1.000 | 0.594 |
| KNN (k=15) | 50.5% | 0.434 | 0.563 | 0.490 |
| Decision Tree | 50.5% | 0.450 | 0.770 | 0.568 |
| Logistic Regression | 50.0% | 0.433 | 0.598 | 0.502 |

**If you only held the stock on days a model predicted "up":** buy and hold lost 46.5% during the 2008 crash; KNN lost 21.1%, Logistic Regression 30.0% and the Decision Tree 31.0%.

## What I learned

- Daily stock direction is very close to random, so all three models land near 50% accuracy. That is an honest and expected result, and it matches what finance research says about short-term price movements.
- The models still beat the naive baseline by about 8 percentage points, because the test period (the 2008 crash) had far more down days than the training period.
- Accuracy alone is misleading here: the models helped mainly by sitting out some of the worst days, which cut losses compared with buy and hold.
- A time-based split matters. A random split would let the model learn from the future and report inflated results.

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib
python stock_prediction.py
```

Charts and `results.json` are written to `outputs/`.

## Files

- `stock_prediction.py`: the full pipeline
- `data/GOOG_daily_2004_2008.csv`: daily OHLCV prices (source: Yahoo Finance)
- `outputs/`: charts, metrics and the console output

**Tools:** Python, Pandas, NumPy, scikit-learn, Matplotlib
