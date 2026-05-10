import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fetch import fetch_and_save
from train import train, load_data, DEVICE
from model import DGPINNNet, VolNet

def evaluate(price_net, vol_net, data_path="options_data.csv", stats=None):
    df = pd.read_csv(data_path)
    S_m, S_s = stats["S"]
    K_m, K_s = stats["K"]
    T_m, T_s = stats["T"]
    p_m, p_s = stats["price"]

    def norm_t(arr, m, s):
        return torch.tensor(((arr - m) / s).astype(np.float32)).unsqueeze(1)

    S_n = norm_t(df["S"].values, S_m, S_s)
    K_n = norm_t(df["K"].values, K_m, K_s)
    T_n = norm_t(df["T"].values, T_m, T_s)

    price_net.eval()
    vol_net.eval()

    with torch.no_grad():
        pred_price_n = price_net(torch.cat([S_n, K_n, T_n], dim=1)).numpy().flatten()
        pred_price = pred_price_n * p_s + p_m

        pred_vol = vol_net(torch.cat([S_n, K_n, T_n], dim=1)).numpy().flatten()

    df["pred_price"] = pred_price
    df["pred_iv"] = pred_vol

    mae = np.mean(np.abs(df["market_price"] - df["pred_price"]))
    rmse = np.sqrt(np.mean((df["market_price"] - df["pred_price"]) ** 2))
    iv_mae = np.mean(np.abs(df["implied_vol"] - df["pred_iv"]))

    print(f"\nPrice MAE  : {mae:.4f}")
    print(f"Price RMSE : {rmse:.4f}")
    print(f"IV MAE     : {iv_mae:.4f}")

    df.to_csv("results.csv", index=False)
    print("Results saved to results.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].scatter(df["market_price"], df["pred_price"], alpha=0.4, s=10)
    lo = min(df["market_price"].min(), df["pred_price"].min())
    hi = max(df["market_price"].max(), df["pred_price"].max())
    axes[0].plot([lo, hi], [lo, hi], "r--")
    axes[0].set_xlabel("Market Price")
    axes[0].set_ylabel("Predicted Price")
    axes[0].set_title("Price: Predicted vs Market")

    axes[1].scatter(df["implied_vol"], df["pred_iv"], alpha=0.4, s=10)
    lo2 = min(df["implied_vol"].min(), df["pred_iv"].min())
    hi2 = max(df["implied_vol"].max(), df["pred_iv"].max())
    axes[1].plot([lo2, hi2], [lo2, hi2], "r--")
    axes[1].set_xlabel("Market IV")
    axes[1].set_ylabel("Predicted IV")
    axes[1].set_title("Implied Volatility: Predicted vs Market")

    sc = axes[2].scatter(df["moneyness"], df["pred_iv"], c=df["T"], cmap="viridis",
                         alpha=0.5, s=10, label="Pred IV")
    axes[2].scatter(df["moneyness"], df["implied_vol"], alpha=0.3, s=10,
                    color="gray", label="Market IV")
    plt.colorbar(sc, ax=axes[2], label="Maturity (T, normalized)")
    axes[2].set_xlabel("Moneyness (S/K)")
    axes[2].set_ylabel("Implied Volatility")
    axes[2].set_title("Volatility Smile by Maturity")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("Plot saved to results.png")
    plt.show()
    return df


if __name__ == "__main__":
    print("Step 1: Fetching options data from Yahoo Finance...")
    fetch_and_save(out_path="options_data.csv")

    print("\nStep 2: Training DG-PINN...")
    price_net, vol_net, stats = train(data_path="options_data.csv", save_dir=".")

    print("\nStep 3: Evaluating...")
    evaluate(price_net, vol_net, data_path="options_data.csv", stats=stats)