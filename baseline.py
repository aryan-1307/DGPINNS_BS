import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ── Reuse the same price network architecture from model.py ──────────────────
class PINNNet(nn.Module):
    """Identical architecture to DGPINNNet for a fair comparison."""
    def __init__(self, hidden=64, depth=5):
        super().__init__()
        layers = [nn.Linear(3, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


DEVICE = torch.device("cpu")
FIXED_SIGMA = 0.25      # Fixed historical volatility for AAPL (vanilla PINN assumption)
RISK_FREE_RATE = 0.05


# ── PDE residual with FIXED sigma (no VolNet) ────────────────────────────────
def bs_residual_fixed(price_net, S_norm, K_norm, T_norm, r,
                      sigma, S_mean, S_std, T_std, P_mean, P_std):
    """
    Black-Scholes residual using a constant sigma.
    dV/dT + 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V = 0
    """
    S_norm = S_norm.requires_grad_(True)
    T_norm = T_norm.requires_grad_(True)

    inp = torch.cat([S_norm, K_norm, T_norm], dim=1)
    V_norm = price_net(inp)
    V = V_norm * P_std + P_mean

    dV_dSnorm = torch.autograd.grad(V.sum(), S_norm, create_graph=True)[0]
    dV_dTnorm = torch.autograd.grad(V.sum(), T_norm, create_graph=True)[0]
    d2V_dSnorm2 = torch.autograd.grad(dV_dSnorm.sum(), S_norm, create_graph=True)[0]

    dV_dS  = dV_dSnorm / S_std
    dV_dT  = (P_std / T_std) * dV_dTnorm
    d2V_dS2 = (P_std / (S_std ** 2)) * d2V_dSnorm2

    S_real = S_norm * S_std + S_mean

    residual = (dV_dT
                + 0.5 * sigma**2 * S_real**2 * d2V_dS2
                + r * S_real * dV_dS
                - r * V)

    return residual / (P_std + 1e-6)


# ── Data loading (mirrors train.py) ─────────────────────────────────────────
def load_data(path="options_data.csv"):
    df = pd.read_csv(path)

    S     = df["S"].values.astype(np.float32)
    K     = df["K"].values.astype(np.float32)
    T     = df["T"].values.astype(np.float32)
    r     = df["r"].values.astype(np.float32)
    price = df["market_price"].values.astype(np.float32)
    iv    = df["implied_vol"].values.astype(np.float32)

    S_m, S_s = S.mean(), S.std()
    K_m, K_s = K.mean(), K.std()
    T_m, T_s = T.mean(), T.std()
    p_m, p_s = price.mean(), price.std()

    S_n = (S - S_m) / S_s
    K_n = (K - K_m) / K_s
    T_n = (T - T_m) / T_s
    p_n = (price - p_m) / p_s

    stats = {
        "S": (S_m, float(S_s)),
        "K": (K_m, float(K_s)),
        "T": (T_m, float(T_s)),
        "price": (p_m, float(p_s)),
    }

    (S_tr, S_v, K_tr, K_v, T_tr, T_v,
     r_tr, r_v, p_tr, p_v, iv_tr, iv_v) = train_test_split(
        S_n, K_n, T_n, r, p_n, iv,
        test_size=0.2, random_state=42       # same split as DG-PINN
    )

    def t(x):
        return torch.tensor(x).unsqueeze(1).to(DEVICE)

    train_data = (t(S_tr), t(K_tr), t(T_tr), t(r_tr), t(p_tr), t(iv_tr))
    val_data   = (t(S_v),  t(K_v),  t(T_v),  t(r_v),  t(p_v),  t(iv_v))

    return train_data, val_data, stats, df


# ── Training ─────────────────────────────────────────────────────────────────
def train_pinn(price_net, train_data, val_data, stats,
               epochs=5000, lr=1e-3, batch=256,
               lambda_pde=0.001, sigma=FIXED_SIGMA, save_path="pinn_best.pt"):
    """
    Two-phase PINN training:
      Phase A (epochs 1-2000) : data-only pre-training
      Phase B (epochs 2001-5000): data + PDE loss
    Total epochs kept same as DG-PINN (2000 + 3000 = 5000).
    """
    S, K, T, r_t, price, _ = train_data
    S_v, K_v, T_v, _, p_v, _ = val_data

    S_mean = torch.tensor(stats["S"][0]).to(DEVICE)
    S_std  = torch.tensor(stats["S"][1]).to(DEVICE)
    T_std  = torch.tensor(stats["T"][1]).to(DEVICE)
    P_mean = torch.tensor(stats["price"][0]).to(DEVICE)
    P_std  = torch.tensor(stats["price"][1]).to(DEVICE)
    r_val  = r_t[0].item()

    mse = nn.MSELoss()
    best_val = float("inf")

    # ── Phase A: data pre-training ───────────────────────────────────────────
    print("\n=== PINN Phase A: Data Pre-training ===")
    opt_a = torch.optim.Adam(price_net.parameters(), lr=lr)
    sch_a = torch.optim.lr_scheduler.StepLR(opt_a, step_size=500, gamma=0.5)
    ds    = TensorDataset(S, K, T, price)
    loader = DataLoader(ds, batch_size=batch, shuffle=True)

    for ep in range(1, 2001):
        price_net.train()
        ep_loss = 0.0
        for sb, kb, tb, pb in loader:
            opt_a.zero_grad()
            pred = price_net(torch.cat([sb, kb, tb], dim=1))
            loss = mse(pred, pb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(price_net.parameters(), 1.0)
            opt_a.step()
            ep_loss += loss.item()
        sch_a.step()
        if ep % 400 == 0:
            price_net.eval()
            with torch.no_grad():
                vp = price_net(torch.cat([S_v, K_v, T_v], dim=1))
                vl = mse(vp, p_v).item()
            print(f"  [Phase A] ep {ep}/2000  train={ep_loss/len(loader):.6f}  val={vl:.6f}")

    # ── Phase B: data + PDE ──────────────────────────────────────────────────
    print("\n=== PINN Phase B: Data + PDE Loss ===")
    opt_b = torch.optim.Adam(price_net.parameters(), lr=5e-4)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=3000)
    ds2   = TensorDataset(S, K, T, price)
    loader2 = DataLoader(ds2, batch_size=batch, shuffle=True)

    for ep in range(1, 3001):
        price_net.train()
        ep_data, ep_pde = 0.0, 0.0
        for sb, kb, tb, pb in loader2:
            sb_c = sb.clone().requires_grad_(True)
            tb_c = tb.clone().requires_grad_(True)
            opt_b.zero_grad()

            pred      = price_net(torch.cat([sb_c, kb, tb_c], dim=1))
            data_loss = mse(pred, pb)

            res      = bs_residual_fixed(price_net, sb_c, kb, tb_c, r_val,
                                         sigma, S_mean, S_std, T_std, P_mean, P_std)
            pde_loss = (res ** 2).mean()

            loss = data_loss + lambda_pde * pde_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(price_net.parameters(), 1.0)
            opt_b.step()
            ep_data += data_loss.item()
            ep_pde  += pde_loss.item()

        sch_b.step()

        if ep % 300 == 0:
            price_net.eval()
            S_vc = S_v.clone().detach().requires_grad_(True)
            T_vc = T_v.clone().detach().requires_grad_(True)
            v_res = bs_residual_fixed(price_net, S_vc, K_v, T_vc, r_val,
                                      sigma, S_mean, S_std, T_std, P_mean, P_std)
            v_pde = (v_res ** 2).mean().item()
            with torch.no_grad():
                vp    = price_net(torch.cat([S_v, K_v, T_v], dim=1))
                v_mse = mse(vp, p_v).item()

            total_val = v_mse + lambda_pde * v_pde
            if total_val < best_val:
                best_val = total_val
                torch.save({"price_net": price_net.state_dict(),
                            "stats": stats}, save_path)

            print(f"  [Phase B] ep {ep}/3000  val_price={v_mse:.6f}  val_pde={v_pde:.6f}")

    print(f"\nBest PINN model saved to {save_path}")


# ── Evaluation ───────────────────────────────────────────────────────────────
def evaluate_pinn(price_net, df, stats, sigma=FIXED_SIGMA, out_csv="pinn_results.csv"):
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
    with torch.no_grad():
        pred_n = price_net(torch.cat([S_n, K_n, T_n], dim=1)).numpy().flatten()

    df = df.copy()
    df["pinn_pred_price"] = pred_n * p_s + p_m
    df["pinn_pred_iv"]    = sigma          # constant for vanilla PINN

    df.to_csv(out_csv, index=False)
    print(f"PINN results saved to {out_csv}")
    return df


# ── Comparison metrics & plots ───────────────────────────────────────────────
def compare(dgpinn_csv="results.csv", pinn_csv="pinn_results.csv"):
    """
    Merge DG-PINN results and PINN results, compute metrics, save comparison.
    Requires results.csv from run.py (DG-PINN) and pinn_results.csv from this file.
    """
    dg  = pd.read_csv(dgpinn_csv)
    pn  = pd.read_csv(pinn_csv)[["K", "T", "pinn_pred_price", "pinn_pred_iv"]]
    df  = dg.merge(pn, on=["K", "T"], how="inner")

    def metrics(true, pred, label):
        mae  = mean_absolute_error(true, pred)
        rmse = np.sqrt(mean_squared_error(true, pred))
        r2   = r2_score(true, pred)
        mape = np.mean(np.abs((true - pred) / true)) * 100
        print(f"\n  [{label}]  MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}  MAPE={mape:.2f}%")
        return {"Model": label, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE(%)": mape}

    rows = []
    print("\n===== Price Prediction =====")
    rows.append(metrics(df["market_price"], df["pred_price"],      "DG-PINN Price"))
    rows.append(metrics(df["market_price"], df["pinn_pred_price"], "PINN    Price"))

    print("\n===== Implied Volatility =====")
    rows.append(metrics(df["implied_vol"], df["pred_iv"],      "DG-PINN IV"))
    rows.append(metrics(df["implied_vol"], df["pinn_pred_iv"], "PINN    IV (fixed σ)"))

    comp = pd.DataFrame(rows)
    comp.to_csv("comparison_results.csv", index=False)
    print("\nComparison saved to comparison_results.csv")

    # ── Plots ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("DG-PINN vs Vanilla PINN — Comparison", fontsize=14, fontweight="bold")

    # Row 1: Price scatter
    for ax, col, title in zip(
        axes[0],
        ["pred_price", "pinn_pred_price"],
        ["DG-PINN: Predicted vs Market Price",
         "PINN: Predicted vs Market Price"]
    ):
        ax.scatter(df["market_price"], df[col], alpha=0.4, s=10)
        lo = min(df["market_price"].min(), df[col].min())
        hi = max(df["market_price"].max(), df[col].max())
        ax.plot([lo, hi], [lo, hi], "r--")
        ax.set_xlabel("Market Price")
        ax.set_ylabel("Predicted Price")
        ax.set_title(title)

    # Price residual distribution
    axes[0][2].hist(df["market_price"] - df["pred_price"],      bins=40, alpha=0.6, label="DG-PINN")
    axes[0][2].hist(df["market_price"] - df["pinn_pred_price"], bins=40, alpha=0.6, label="PINN")
    axes[0][2].axvline(0, color="red", linestyle="--")
    axes[0][2].set_xlabel("Residual (Market - Predicted)")
    axes[0][2].set_title("Price Residual Distribution")
    axes[0][2].legend()

    # Row 2: Volatility smile
    for ax, col, title in zip(
        axes[1],
        ["pred_iv", "pinn_pred_iv"],
        ["DG-PINN: Volatility Smile", "PINN: Volatility Smile (Fixed σ)"]
    ):
        sc = ax.scatter(df["moneyness"], df[col], c=df["T"], cmap="viridis",
                        alpha=0.5, s=10, label="Predicted IV")
        ax.scatter(df["moneyness"], df["implied_vol"], alpha=0.3, s=10,
                   color="gray", label="Market IV")
        plt.colorbar(sc, ax=ax, label="T (years)")
        ax.set_xlabel("Moneyness (S/K)")
        ax.set_ylabel("Implied Volatility")
        ax.set_title(title)
        ax.legend(fontsize=7)

    # Bar chart: MAE comparison
    price_rows = comp[comp["Model"].str.contains("Price")]
    axes[1][2].bar(["DG-PINN", "PINN"],
                   price_rows["MAE"].values,
                   color=["steelblue", "salmon"])
    axes[1][2].set_ylabel("Price MAE")
    axes[1][2].set_title("Price MAE: DG-PINN vs PINN")
    for i, v in enumerate(price_rows["MAE"].values):
        axes[1][2].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig("comparison.png", dpi=150)
    print("Comparison plot saved to comparison.png")
    plt.show()

    return comp


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading data...")
    train_data, val_data, stats, df_full = load_data("options_data.csv")

    print("Building PINN model...")
    price_net = PINNNet(hidden=64, depth=5).to(DEVICE)

    print("Training PINN...")
    train_pinn(price_net, train_data, val_data, stats,
               epochs=5000, lr=1e-3, batch=256,
               lambda_pde=0.001, sigma=FIXED_SIGMA,
               save_path="pinn_best.pt")

    # Reload best checkpoint
    ckpt = torch.load("pinn_best.pt", weights_only=False)
    price_net.load_state_dict(ckpt["price_net"])

    print("\nEvaluating PINN...")
    evaluate_pinn(price_net, df_full, stats,
                  sigma=FIXED_SIGMA, out_csv="pinn_results.csv")

    print("\nRunning comparison with DG-PINN...")
    compare(dgpinn_csv="results.csv", pinn_csv="pinn_results.csv")