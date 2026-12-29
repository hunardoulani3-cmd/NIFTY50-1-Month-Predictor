# NIFTY 50 one-month predictor 

import difflib
import io
import os
import time
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from curl_cffi import requests
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

H = 21 # prediction window is 21 trading days (about 1 month)
green, red, gold, dark = "#47A282", "#CA3319", "#E8C93D", "#2B2B2B"
plt.style.use("seaborn-v0_8-whitegrid")
os.makedirs("data", exist_ok=True)


# NIFTY 50 list with sectors 
def get_nifty50():
    path = "data/nifty50_list.csv"
    try:
        url = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.to_csv(path, index=False) # saves a copy for next time
    except Exception:
        df = pd.read_csv(path) # uses the saved copy if NSE is unreachable
    return dict(zip(df["Symbol"].str.strip(), df["Industry"].str.strip()))

SECTOR = get_nifty50()                        
SYMBOLS = list(SECTOR)
print(f"{len(SYMBOLS)} NIFTY 50 stocks found")


# Price data 
def get_prices(symbol):
    path = f"data/{symbol}.csv"
    fresh = os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600 #saved copy is less than 12 hours old
    if not fresh:
        try:
            df = yf.Ticker(symbol + ".NS").history(start="2017-01-01", auto_adjust=True)
            if df.empty:
                raise ValueError("no data from Yahoo")
            df.index = df.index.tz_localize(None)
            df[["Open", "High", "Low", "Close", "Volume"]].to_csv(path)
            time.sleep(0.5) # avoid overloading Yahoo
        except Exception:
            if not os.path.exists(path): # no saved copy 
                raise
    return pd.read_csv(path, index_col=0, parse_dates=True)


# Important features
FEATURES = ["open_close", "low_high", "ret_1m", "ret_3m", "results_season"]

def add_features(df):
    df = df.copy()
    df["open_close"] = (df["Open"] - df["Close"]) / df["Close"] # day's move, as a fraction
    df["low_high"] = (df["Low"] - df["High"]) / df["Close"] # day's range
    df["ret_1m"] = df["Close"] / df["Close"].shift(21) - 1 # last month's return
    df["ret_3m"] = df["Close"] / df["Close"].shift(63) - 1 # last 3 months' return
    df["results_season"] = df.index.month.isin([1, 4, 7, 10]).astype(int) # Indian results by quarterly season: Jan, Apr, Jul, Oct

    df["future_close"] = df["Close"].shift(-H) # price one month later
    df["target"] = (df["future_close"] > df["Close"]).astype(int) # 1 means higher in a month
    df["future_return"] = df["future_close"] / df["Close"] - 1 # % change over the month
    return df


# Train the models for one stock
def predict(symbol):
    df = add_features(get_prices(symbol))
    ok = df.dropna(subset=FEATURES)
    latest = ok.iloc[[-1]] # today: we predict one month ahead from here
    data = ok.dropna(subset=["future_close"]) # days where the outcome is already known
    split = int(len(data) * 0.8) # oldest 80% train, newest 20% test
    train = data.iloc[:split - H] # gap so training outcomes don't overlap the test
    test = data.iloc[split:]

    # Model 1: Will it be higher in a month? (Probability)
    classifier = make_pipeline(StandardScaler(), LogisticRegression())
    classifier.fit(train[FEATURES], train["target"])
    auc = roc_auc_score(test["target"], classifier.predict_proba(test[FEATURES])[:, 1])
    p_up = classifier.predict_proba(latest[FEATURES])[0, 1]

    # Model 2: How much will it change in a month? (Estimated Price)
    regressor = make_pipeline(StandardScaler(), Ridge())
    regressor.fit(train[FEATURES], train["future_return"])
    pred_return = regressor.predict(latest[FEATURES])[0]
    return df, p_up, auc, pred_return


# Run all 50 stocks
rows = []
for s in SYMBOLS:
    try:
        df, p_up, auc, pred_return = predict(s)
        last = df["Close"].iloc[-1]
        rows.append({"Stock": s, "Sector": SECTOR[s], "Last_Close": last,
                     "Chance_Up_1m": p_up, "Pred_Return": pred_return,
                     "Pred_Price": last * (1 + pred_return), "AUC": auc})
    except Exception as e:
        print(f"{s} skipped: {e}")
if not rows:
    raise SystemExit("No stock worked. Check your internet connection and read the messages above.")

results = pd.DataFrame(rows)
p = results["Chance_Up_1m"]
results["Signal"] = np.where(p >= 0.55, "Leaning up", np.where(p <= 0.45, "Leaning down", "No clear signal"))
results["Reliable"] = np.where(results["AUC"] >= 0.55, "Okay", "Weak")
results.index = range(1, len(results) + 1)
results.round(3).to_csv("nifty_signals.csv")

show = results[["Stock", "Sector", "Last_Close", "Pred_Price", "Chance_Up_1m", "Signal", "Reliable"]]
print(show.round(2).to_string())
print(f"\n{(results['AUC'] >= 0.55).sum()} of {len(results)} models scored 0.55 or above "
      f"(0.50 = coin flip).")

# Chart 1: Estimated one-month return by sector
sec = results.groupby("Sector")["Pred_Return"].agg(["mean", "count"]).sort_values("mean")
vals = sec["mean"] * 100

fig, ax = plt.subplots(figsize=(10, 0.55 * len(sec) + 2.5))
bars = ax.barh(sec.index, vals, color=[green if v > 0 else red for v in vals], height=0.65)
ax.axvline(0, color="grey", linewidth=0.8)
pad = max(vals.abs().max() * 0.03, 0.02)
for bar, v, n in zip(bars, vals, sec["count"]):
    ax.text(v + (pad if v >= 0 else -pad), bar.get_y() + bar.get_height() / 2,
            f"{v:+.1f}%  ({n})", va="center", ha="left" if v >= 0 else "right", fontsize=9)
ax.margins(x=0.25)
ax.set_title("Estimated 1-month return by sector (average of NIFTY 50 stocks)",
             loc="left", fontsize=13, fontweight="bold")
ax.set_xlabel("Estimated return over the next ~21 trading days (%); number of stocks in brackets")
ax.grid(axis="y", visible=False)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.text(0.01, 0.01, "Simple models with weak accuracy: an illustration, not investment advice.",
         fontsize=8, color="grey")
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig("chart1_sectors.png", dpi=200)
plt.close()
print("Saved: nifty_signals.csv, chart1_sectors.png")


# Chart 2: Price trend and estimate for one company
def plot_stock(name):
    symbol = name.strip().upper().replace(".NS", "")
    if symbol not in SECTOR:
        print(f"'{name.strip()}' is not in the NIFTY 50 list.")

    df, p_up, auc, pred_return = predict(symbol)
    price = df["Close"].iloc[-120:] # last 6 months
    avg50 = df["Close"].rolling(50).mean().iloc[-120:] # 50-day average or the recent trend
    last = price.iloc[-1]
    est = last * (1 + pred_return)
    est_date = price.index[-1] + pd.offsets.BDay(H)
    color = green if pred_return >= 0 else red

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(price.index, price, color=dark, linewidth=2, label="Close price")
    ax.plot(avg50.index, avg50, color=gold, linestyle="--", linewidth=2, label="50-day average (trend)")
    ax.plot([price.index[-1], est_date], [last, est], color=color, linestyle=":", linewidth=2.5)
    ax.scatter([est_date], [est], color=color, s=180, marker="*", zorder=5,
               label=f"Estimated price in ~1 month: ₹{est:,.0f} ({pred_return:+.1%})")
    ax.set_title(f"{symbol}  |  {SECTOR[symbol]}", loc="left", fontsize=13, fontweight="bold")
    ax.set_ylabel("Price (₹)")
    ax.legend(loc="best", fontsize=9)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, f"Model: {p_up:.0%} chance of being higher in a month  |  "
             f"accuracy score (AUC) {auc:.2f}, where 0.50 = coin flip", fontsize=9, color="grey")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(f"stock_{symbol}.png", dpi=200)

    uptrend = price.iloc[-1] > avg50.iloc[-1]
    print(f"\nTrend: Price is {'above' if uptrend else 'below'} its 50-day average "
          f"({'uptrend' if uptrend else 'downtrend'}).")
    print(f"Model: {p_up:.0%} chance of being higher in a month; estimated price ₹{est:,.0f} "
          f"({pred_return:+.1%}).")
    print("The model", "AGREES with" if uptrend == (p_up >= 0.5) else "DISAGREES with", "the trend.")
    print("Reliability:", "some skill on unseen data." if auc >= 0.55
          else "weak (close to a coin flip), so do not read much into it.")
    plt.show()

while True:
    name = input("\nCompany symbol to plot: ")
    if not name.strip():
        break
    try:
        plot_stock(name)
    except Exception as e:
        print(f"Could not plot {name}: {e}")
        
        
        
