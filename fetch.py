import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime

TICKER = "AAPL"
RISK_FREE_RATE = 0.05

def black_scholes_call(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return np.nan
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def implied_vol_bisection(market_price, S, K, T, r, tol=1e-5, max_iter=500):
    if T <= 0 or market_price <= 0:
        return np.nan
    lo, hi = 1e-4, 5.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        price = black_scholes_call(S, K, T, r, mid)
        if np.isnan(price):
            return np.nan
        if abs(price - market_price) < tol:
            return mid
        if price < market_price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

def fetch_and_save(ticker=TICKER, r=RISK_FREE_RATE, out_path="options_data.csv"):
    tk = yf.Ticker(ticker)
    spot = tk.history(period="1d")["Close"].iloc[-1]
    today = datetime.today()

    rows = []
    for exp_str in tk.options:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d")
        T = (exp_date - today).days / 365.0
        if T <= 0.02 or T > 2.0:
            continue

        chain = tk.option_chain(exp_str).calls
        chain = chain[(chain["bid"] > 0) & (chain["ask"] > 0)].copy()
        chain["mid"] = (chain["bid"] + chain["ask"]) / 2.0
        chain = chain[(chain["mid"] > 0.5) & (chain["volume"] > 10)].copy()

        for _, row in chain.iterrows():
            K = row["strike"]
            mid = row["mid"]
            moneyness = spot / K
            if moneyness < 0.7 or moneyness > 1.3:
                continue
            iv = implied_vol_bisection(mid, spot, K, T, r)
            if iv is None or np.isnan(iv) or iv < 0.01 or iv > 3.0:
                continue
            rows.append({
                "S": spot,
                "K": K,
                "T": T,
                "r": r,
                "market_price": mid,
                "implied_vol": iv,
                "moneyness": moneyness
            })

    df = pd.DataFrame(rows).drop_duplicates()
    df = df.sort_values("T").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df.describe())
    return df

if __name__ == "__main__":
    fetch_and_save()