# Project: Fantastic Potato (GPU-Parallel Energy-Constrained Modular Cores)
"""
5-Task Split-MNIST Continual Learning Benchmark
Compares:
  1. Standard Dense MLP (baseline)
  2. EnergyConstrainedModularNet (Hard-Concrete L0 + Low-Rank I/O + Asymmetric Coupling Isolation)

Usage (on local GPU or Google Colab):
  pip install torch torchvision
  python split_mnist_benchmark.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class HardConcreteL0Gate(nn.Module):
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
        g = (s * (self.zeta - self.gamma) + self.gamma).clamp(0.0, 1.0)
        l0_penalty = torch.sigmoid(self.alpha - self.offset).sum()
        return g, l0_penalty


class EnergyConstrainedModularNet(nn.Module):
    def __init__(
        self,
        d_in: int = 784,
        n_classes: int = 10,
        k_cores: int = 16,
        d_core: int = 128,
        d_io: int = 8,
        t_steps: int = 2,
    ):
        super().__init__()
        self.k_cores = k_cores
        self.d_io = d_io
        self.t_steps = t_steps

        self.bypass = nn.Linear(d_in, n_classes)
        self.in_to_io = nn.Linear(d_in, k_cores * d_io, bias=False)

        self.W_up = nn.Parameter(torch.randn(k_cores, d_io, d_core) / math.sqrt(d_io))
        self.b_up = nn.Parameter(torch.zeros(k_cores, d_core))
        self.W_down = nn.Parameter(torch.randn(k_cores, d_core, d_io) / math.sqrt(d_core))
        self.b_down = nn.Parameter(torch.zeros(k_cores, d_io))

        self.W_mix = nn.Parameter(torch.eye(k_cores) * 0.6 + torch.randn(k_cores, k_cores) * 0.02)
        self.W_io_out = nn.Parameter(torch.randn(k_cores, d_io, n_classes) / math.sqrt(k_cores * d_io))
        self.gates = HardConcreteL0Gate(k_cores)

        # Masks for continual learning asymmetric coupling isolation
        self.register_buffer("frozen_cores_mask", torch.zeros(k_cores, dtype=torch.bool))
        self.register_buffer("frozen_heads_mask", torch.zeros(n_classes, dtype=torch.bool))
        self.register_buffer("mix_mask", torch.ones(k_cores, k_cores))
        self.register_buffer("out_mask", torch.ones(k_cores, d_io, n_classes))

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        g, l0_energy = self.gates()
        z0 = self.in_to_io(x).view(B, self.k_cores, self.d_io)
        z = z0

        W_mix_eff = self.W_mix * self.mix_mask
        for _ in range(self.t_steps):
            h = F.silu(torch.einsum("bki,kih->bkh", z, self.W_up) + self.b_up)
            core_out = torch.einsum("bkh,kho->bko", h, self.W_down) + self.b_down
            core_gated = core_out * g.view(1, self.k_cores, 1)
            z = z0 + torch.einsum("kl,blo->bko", W_mix_eff, core_gated)

        W_out_eff = self.W_io_out * self.out_mask
        logits = self.bypass(x) + torch.einsum("bko,koc,k->bc", z, W_out_eff, g)
        return logits, l0_energy, g

    @torch.no_grad()
    def lock_task(self, task_classes):
        """Freeze active cores and isolate old heads from future newly-spawned cores."""
        self.eval()
        _, g_eval = self.gates()
        active_now = g_eval > 0.05
        self.frozen_cores_mask |= active_now
        for c in task_classes:
            self.frozen_heads_mask[c] = True

        dormant = ~self.frozen_cores_mask
        # Prevent future dormant cores from corrupting frozen cores' bus or old task heads
        for k_old in torch.where(self.frozen_cores_mask)[0]:
            self.mix_mask[k_old, dormant] = 0.0
        for c in torch.where(self.frozen_heads_mask)[0]:
            self.out_mask[dormant, :, c] = 0.0
        self.train()

    def zero_frozen_grads(self):
        if self.frozen_cores_mask.any():
            fc = self.frozen_cores_mask
            if self.gates.alpha.grad is not None:
                self.gates.alpha.grad[fc] = 0.0
            if self.W_up.grad is not None:
                self.W_up.grad[fc] = 0.0
                self.b_up.grad[fc] = 0.0
                self.W_down.grad[fc] = 0.0
                self.b_down.grad[fc] = 0.0
                self.W_mix.grad[fc, :] = 0.0
            if self.in_to_io.weight.grad is not None:
                w_grad = self.in_to_io.weight.grad.view(self.k_cores, self.d_io, -1)
                w_grad[fc] = 0.0
        if self.frozen_heads_mask.any():
            fh = self.frozen_heads_mask
            if self.W_io_out.grad is not None:
                self.W_io_out.grad[:, :, fh] = 0.0
            if self.bypass.weight.grad is not None:
                self.bypass.weight.grad[fh, :] = 0.0
                self.bypass.bias.grad[fh] = 0.0


class DenseMLP(nn.Module):
    def __init__(self, d_in: int = 784, d_hidden: int = 256, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def get_task_loaders(train_ds, test_ds, classes, batch_size=128):
    tr_idx = [i for i, (_, y) in enumerate(train_ds) if y in classes]
    te_idx = [i for i, (_, y) in enumerate(test_ds) if y in classes]
    return (
        DataLoader(Subset(train_ds, tr_idx), batch_size=batch_size, shuffle=True),
        DataLoader(Subset(test_ds, te_idx), batch_size=256, shuffle=False),
    )


@torch.no_grad()
def evaluate_accuracy(model, loader, device, is_modular=False):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x = x.view(x.size(0), -1).to(device)
        y = y.to(device)
        logits = model(x)[0] if is_modular else model(x)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def run_benchmark():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_ds = datasets.MNIST("./data", train=True, download=True, transform=tf)
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=tf)

    tasks = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    loaders = [get_task_loaders(train_ds, test_ds, cls) for cls in tasks]

    modular = EnergyConstrainedModularNet(k_cores=16, d_core=128, d_io=8, t_steps=2).to(device)
    mlp = DenseMLP(d_hidden=256).to(device)

    opt_mod = torch.optim.Adam(modular.parameters(), lr=3e-3)
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=1e-3)

    lambda_l0 = 0.005
    epochs_per_task = 5

    for t_id, (cls, (tr_loader, _)) in enumerate(zip(tasks, loaders)):
        print(f"\n--- Training Task {t_id + 1}: Digits {cls} ---")
        for _ in range(epochs_per_task):
            modular.train()
            mlp.train()
            for x, y in tr_loader:
                x = x.view(x.size(0), -1).to(device)
                y = y.to(device)

                # Modular step
                opt_mod.zero_grad()
                logits, l0_cost, _ = modular(x)
                loss_mod = F.cross_entropy(logits, y) + lambda_l0 * l0_cost
                loss_mod.backward()
                modular.zero_frozen_grads()
                opt_mod.step()
                with torch.no_grad():
                    modular.gates.alpha.clamp_(-1.75, 4.0)

                # Dense MLP step
                opt_mlp.zero_grad()
                loss_mlp = F.cross_entropy(mlp(x), y)
                loss_mlp.backward()
                opt_mlp.step()

        modular.lock_task(cls)

        # Evaluate all seen tasks so far
        mod_accs = [evaluate_accuracy(modular, loaders[i][1], device, is_modular=True) for i in range(t_id + 1)]
        mlp_accs = [evaluate_accuracy(mlp, loaders[i][1], device, is_modular=False) for i in range(t_id + 1)]
        with torch.no_grad():
            modular.eval()
            active_k = (modular.gates()[0] > 0.01).sum().item()
        print(f"Modular ({active_k:2d}/16 cores) | Task Accs: {[round(a, 1) for a in mod_accs]} | Avg: {sum(mod_accs)/len(mod_accs):.1f}%")
        print(f"Dense MLP (100% cap)  | Task Accs: {[round(a, 1) for a in mlp_accs]} | Avg: {sum(mlp_accs)/len(mlp_accs):.1f}%")


if __name__ == "__main__":
    run_benchmark()
