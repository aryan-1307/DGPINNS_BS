import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from model import DGPINNNet, VolNet, bs_residual

DEVICE = torch.device("cpu")

def load_data(path="options_data.csv"):
    df = pd.read_csv(path)

    S = df["S"].values.astype(np.float32)
    K = df["K"].values.astype(np.float32)
    T = df["T"].values.astype(np.float32)
    r = df["r"].values.astype(np.float32)
    price = df["market_price"].values.astype(np.float32)
    iv = df["implied_vol"].values.astype(np.float32)

    S_m, S_s = S.mean(), S.std()
    K_m, K_s = K.mean(), K.std()
    T_m, T_s = T.mean(), T.std()
    p_m, p_s = price.mean(), price.std()

    S_n = (S - S_m) / S_s
    K_n = (K - K_m) / K_s
    T_n = (T - T_m) / T_s
    p_n = (price - p_m) / p_s
    iv_n = iv
    
    stats = {
        "S": (S_m, float(S_s)),
        "K": (K_m, float(K_s)),
        "T": (T_m, float(T_s)),
        "price": (p_m, float(p_s)),
    }
    
    (S_train, S_val,
     K_train, K_val,
     T_train, T_val,
     r_train, r_val,
     p_train, p_val,
     iv_train, iv_val) = train_test_split(
         S_n, K_n, T_n, r, p_n, iv_n,
         test_size=0.2, 
         random_state=42 
     )

    def t(x):
        return torch.tensor(x).unsqueeze(1).to(DEVICE)
    
    train_data = (t(S_train), t(K_train), t(T_train), t(r_train), t(p_train), t(iv_train))
    val_data = (t(S_val), t(K_val), t(T_val), t(r_val), t(p_val), t(iv_val))
    
    return train_data, val_data, stats


def phase1(price_net, train_data, val_data, epochs=2000, lr=1e-3, batch=256):
    S, K, T, _, price, _ = train_data
    S_v, K_v, T_v, _, p_v, _ = val_data
    
    opt = torch.optim.Adam(price_net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.5)
    ds = TensorDataset(S, K, T, price)
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    mse = nn.MSELoss()

    for ep in range(1, epochs + 1):
        price_net.train()
        ep_loss = 0.0
        for sb, kb, tb, pb in loader:
            opt.zero_grad()
            pred = price_net(torch.cat([sb, kb, tb], dim=1))
            loss = mse(pred, pb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(price_net.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
        
        scheduler.step()

        if ep % 200 == 0:
            price_net.eval()
            with torch.no_grad():
                v_pred = price_net(torch.cat([S_v, K_v, T_v], dim=1))
                v_loss = mse(v_pred, p_v).item()
                print(f"  [Phase 1] ep {ep}/{epochs} train_loss={ep_loss/len(loader):.6f} val_loss={v_loss:.6f}")


def phase1_vol(vol_net, train_data, val_data, epochs=1000, lr=1e-3, batch=256):
    S, K, T, _, _, iv = train_data
    S_v, K_v, T_v, _, _, iv_v = val_data

    opt = torch.optim.Adam(vol_net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=300, gamma=0.5)

    ds = TensorDataset(S, K, T, iv)
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    mse = nn.MSELoss()

    for ep in range(1, epochs + 1):
        vol_net.train()
        ep_loss = 0.0
        for sb, kb, tb, ivb in loader:
            opt.zero_grad()
            pred_iv = vol_net(torch.cat([sb, kb, tb], dim=1))
            loss = mse(pred_iv, ivb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vol_net.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()

        scheduler.step()

        if ep % 200 == 0:
            vol_net.eval()
            with torch.no_grad():
                v_pred = vol_net(torch.cat([S_v, K_v, T_v], dim=1))
                v_loss = mse(v_pred, iv_v).item()
            print(f"  [Phase 1.5] ep {ep}/{epochs} train_iv_loss={ep_loss/len(loader):.6f} val_iv_loss={v_loss:.6f}")


def phase2(price_net, vol_net, train_data, val_data, stats,
           epochs=3000, lr=5e-4, batch=256, lambda_pde=0.001, save_dir="."):
    S, K, T, r_t, price, iv = train_data
    S_v, K_v, T_v, r_v_t, p_v, iv_v = val_data
    
    S_mean = torch.tensor(stats["S"][0]).to(DEVICE)
    S_std = torch.tensor(stats["S"][1]).to(DEVICE)
    T_std = torch.tensor(stats["T"][1]).to(DEVICE)
    P_mean = torch.tensor(stats["price"][0]).to(DEVICE)
    P_std = torch.tensor(stats["price"][1]).to(DEVICE)
    r_val = r_t[0].item()

    opt = torch.optim.Adam(list(price_net.parameters()) + list(vol_net.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds = TensorDataset(S, K, T, price, iv)
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    mse = nn.MSELoss()

    best_total_val = float('inf')

    for ep in range(1, epochs + 1):
        price_net.train(); vol_net.train()
        ep_data, ep_pde = 0.0, 0.0
        for sb, kb, tb, pb, ivb in loader:
            sb_c = sb.clone().requires_grad_(True)
            tb_c = tb.clone().requires_grad_(True)
            opt.zero_grad()

            pred = price_net(torch.cat([sb_c, kb, tb_c], dim=1))
            data_loss = mse(pred, pb)
            pred_iv = vol_net(torch.cat([sb_c, kb, tb_c], dim=1))
            iv_loss = mse(pred_iv, ivb)

            res = bs_residual(price_net, vol_net, sb_c, kb, tb_c, r_val, S_mean, S_std, T_std, P_mean, P_std)
            pde_loss = (res ** 2).mean()

            loss = data_loss + 0.5 * iv_loss + lambda_pde * pde_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(price_net.parameters()) + list(vol_net.parameters()), 1.0)
            opt.step()
            ep_data += data_loss.item()
            ep_pde += pde_loss.item()

        scheduler.step()

        if ep % 300 == 0:
            price_net.eval(); vol_net.eval()
            
            S_v_c = S_v.clone().detach().requires_grad_(True)
            T_v_c = T_v.clone().detach().requires_grad_(True)
            
            v_res = bs_residual(price_net, vol_net, S_v_c, K_v, T_v_c, r_val, S_mean, S_std, T_std, P_mean, P_std)
            v_pde_loss = (v_res ** 2).mean().item()

            with torch.no_grad():
                v_price_pred = price_net(torch.cat([S_v, K_v, T_v], dim=1))
                v_price_loss = mse(v_price_pred, p_v).item()
                
                # Added IV Validation Loss
                v_iv_pred = vol_net(torch.cat([S_v, K_v, T_v], dim=1))
                v_iv_loss = mse(v_iv_pred, iv_v).item()
                
            # Updated total validation metric
            total_val = v_price_loss + 0.5 * v_iv_loss + (lambda_pde * v_pde_loss)
            
            if total_val < best_total_val:
                best_total_val = total_val
                torch.save({
                    "price_net": price_net.state_dict(),
                    "vol_net": vol_net.state_dict(),
                    "stats": stats
                }, f"{save_dir}/dgpinn_best.pt")

            # Updated print statement
            print(f"  [Phase 2] ep {ep}/{epochs} val_price={v_price_loss:.6f} val_iv={v_iv_loss:.6f} val_pde={v_pde_loss:.6f}")


def train(data_path="options_data.csv", save_dir="."):
    train_data, val_data, stats = load_data(data_path)

    price_net = DGPINNNet(hidden=64, depth=5).to(DEVICE)
    vol_net = VolNet(hidden=32, depth=3).to(DEVICE)

    print("\n=== Phase 1: Data Pre-training (price_net only) ===")
    phase1(price_net, train_data, val_data, epochs=2000, lr=1e-3, batch=256)
    print("\n=== Phase1.5: Volatility Pre-training ===")
    phase1_vol(vol_net, train_data, val_data, epochs=1000, lr=1e-3, batch=256)

    print("\n=== Phase 2: DG-PINN Fine-tuning (price_net + vol_net + PDE) ===")
    phase2(price_net, vol_net, train_data, val_data, stats,
            epochs=3000, lr=5e-4, batch=256, lambda_pde=0.001, save_dir=save_dir)

    checkpoint = torch.load(f"{save_dir}/dgpinn_best.pt", weights_only=False)
    price_net.load_state_dict(checkpoint["price_net"])
    vol_net.load_state_dict(checkpoint["vol_net"])

    # Optional: Save final numerical results (Placeholder for metrics logic)
    # pd.DataFrame(metrics).to_csv(f"{save_dir}/numerical_results.csv", index=False)

    print(f"\nTraining complete. Best model reloaded and saved to {save_dir}/dgpinn_best.pt")
    return price_net, vol_net, stats
