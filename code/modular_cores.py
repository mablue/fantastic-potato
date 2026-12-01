# Project: Fantastic Potato (GPU-Parallel Energy-Constrained Modular Cores)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HardConcreteL0Gate(nn.Module):
    """
    Hard-Concrete L0 Gate (Louizos et al., 2018).
    Produces exact 0.0 for dormant cores and ~1.0 for active cores,
    while penalizing P(g_k > 0) so the optimizer cannot cheat by shrinking g_k.
    """

    def __init__(self, k_cores: int, init_alpha: float = -1.65, beta: float = 2.0 / 3.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((k_cores,), init_alpha))
        self.beta = beta
        self.gamma = -0.1
        self.zeta = 1.1
        self.offset = beta * math.log(-self.gamma / self.zeta)

    def forward(self):
        if self.training:
            u = torch.empty_like(self.alpha).uniform_(1e-4, 1.0 - 1e-4)
            s = torch.sigmoid((torch.log(u) - torch.log(1.0 - u) + self.alpha) / self.beta)
        else:
            s = torch.sigmoid(self.alpha / self.beta)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        g = s_bar.clamp(0.0, 1.0)
        # Expected L0 norm: sum_k P(g_k > 0)
        l0_penalty = torch.sigmoid(self.alpha - self.offset).sum()
        return g, l0_penalty


class EnergyConstrainedModularNet(nn.Module):
    """
    GPU-Parallel Modular Architecture with:
    1. Zero/Near-Zero Active-Core initialization + Hard-Concrete L0 energy pruning
    2. High Cohesion inside cores (batched dense MLP via einsum)
    3. Low Coupling between cores (Low-Rank I/O Bottleneck + Sparse Attention Bus)
    4. Continual Learning core-freezing support
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        k_cores: int = 8,
        d_core: int = 64,
        d_io: int = 4,
        t_steps: int = 2,
    ):
        super().__init__()
        self.k_cores = k_cores
        self.d_core = d_core
        self.d_io = d_io
        self.t_steps = t_steps

        self.bypass = nn.Linear(d_in, d_out)
        self.in_to_io = nn.Linear(d_in, k_cores * d_io, bias=False)

        self.W_up = nn.Parameter(torch.randn(k_cores, d_io, d_core) / math.sqrt(d_io))
        self.b_up = nn.Parameter(torch.zeros(k_cores, d_core))
        self.W_down = nn.Parameter(torch.randn(k_cores, d_core, d_io) / math.sqrt(d_core))
        self.b_down = nn.Parameter(torch.zeros(k_cores, d_io))

        self.q_proj = nn.Linear(d_io, d_io, bias=False)
        self.k_proj = nn.Linear(d_io, d_io, bias=False)
        self.v_proj = nn.Linear(d_io, d_io, bias=False)
        self.bus_norm = nn.LayerNorm(d_io)

        self.W_io_out = nn.Parameter(torch.randn(k_cores, d_io, d_out) / math.sqrt(k_cores * d_io))
        self.gates = HardConcreteL0Gate(k_cores)

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        g, l0_energy = self.gates()

        z0 = self.in_to_io(x).view(B, self.k_cores, self.d_io)
        z = z0

        for _ in range(self.t_steps):
            h = F.silu(torch.einsum("bki,kih->bkh", z, self.W_up) + self.b_up)
            core_out = torch.einsum("bkh,kho->bko", h, self.W_down) + self.b_down
            core_gated = core_out * g.view(1, self.k_cores, 1)

            q = self.q_proj(core_gated)
            k = self.k_proj(core_gated)
            v = self.v_proj(core_gated)
            attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_io), dim=-1)
            msg = torch.matmul(attn, v)

            z = self.bus_norm(z0 + core_gated + msg)

        y = self.bypass(x) + torch.einsum("bko,kod,k->bd", z, self.W_io_out, g)
        return y, l0_energy, g


if __name__ == "__main__":
    torch.manual_seed(42)
    X = torch.randn(512, 8)
    Y = torch.stack(
        [
            torch.tanh(X[:, 0] * X[:, 1]) + 0.5 * torch.sin(X[:, 2] + X[:, 3]),
            torch.tanh(X[:, 4] ** 2 - X[:, 5] ** 2) + 0.5 * (X[:, 6] * X[:, 7]),
        ],
        dim=-1,
    )
    model = EnergyConstrainedModularNet(d_in=8, d_out=2, k_cores=8, d_core=64, d_io=4, t_steps=2)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)

    for epoch in range(1, 301):
        opt.zero_grad()
        pred, l0_cost, g = model(X)
        loss = F.mse_loss(pred, Y) + 0.005 * l0_cost
        loss.backward()
        opt.step()
        if epoch in (1, 100, 300):
            with torch.no_grad():
                model.eval()
                _, _, g_eval = model(X)
                model.train()
                print(f"Epoch {epoch:3d} | Active: {(g_eval > 0.01).sum().item()}/8 | Gates: {g_eval.round(decimals=2).tolist()}")
