import torch
import torch.nn as nn

class DGPINNNet(nn.Module):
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


class VolNet(nn.Module):
    def __init__(self, hidden=32, depth=3):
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
        return torch.nn.functional.softplus(self.net(x)) + 0.01


def bs_residual(price_net, vol_net, S_norm, K_norm, T_norm, r, S_mean, S_std, T_std, P_mean, P_std):
    S_norm = S_norm.requires_grad_(True)
    T_norm = T_norm.requires_grad_(True)

    inp = torch.cat([S_norm, K_norm, T_norm], dim=1)
    V_norm = price_net(inp)
    V = V_norm * P_std + P_mean

    dV_dSnorm = torch.autograd.grad(V.sum(), S_norm, create_graph=True)[0]
    dV_dTnorm = torch.autograd.grad(V.sum(), T_norm, create_graph=True)[0]
    d2V_dSnorm2 = torch.autograd.grad(dV_dSnorm.sum(), S_norm, create_graph=True)[0]

    dV_dS = dV_dSnorm / S_std
    dV_dT = (P_std / T_std) * dV_dTnorm
    d2V_dS2 = (P_std / (S_std ** 2)) * d2V_dSnorm2

    vol_inp = torch.cat([S_norm, K_norm, T_norm], dim=1)
    sigma = vol_net(vol_inp)

    S_real = S_norm * S_std + S_mean

    residual = dV_dT + 0.5 * sigma**2 * S_real**2 * d2V_dS2 + r * S_real * dV_dS - r * V
    return residual /(P_std + 1e-6)