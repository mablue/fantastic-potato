import numpy as np

np.random.seed(42)

# 2-Phase Continual Learning Benchmark: Compositional 8D -> 2D
N_SAMPLES = 800
D_IN = 8
D_OUT = 2
X = np.random.randn(N_SAMPLES, D_IN)
Y = np.zeros((N_SAMPLES, D_OUT))
Y[:, 0] = np.tanh(X[:, 0] * X[:, 1]) + 0.5 * np.sin(X[:, 2] + X[:, 3])
Y[:, 1] = np.tanh(X[:, 4] ** 2 - X[:, 5] ** 2) + 0.5 * (X[:, 6] * X[:, 7])

X_tr, Y_tr = X[:600], Y[:600]
X_va, Y_va = X[600:], Y[600:]

K_CORES = 8
D_CORE = 32
D_IO = 4
T_STEPS = 2

BETA = 2.0 / 3.0
GAMMA = -0.1
ZETA = 1.1
OFFSET = BETA * np.log(-GAMMA / ZETA)
LAMBDA_L0 = 0.004

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

def silu(z):
    s = sigmoid(z)
    return z * s, s + z * s * (1.0 - s)

# --- 1. OUR MODEL: Energy-Constrained Modular Cores ---
params = {
    'W_bypass': np.random.randn(D_IN, D_OUT) * 0.02,
    'b_bypass': np.zeros((1, D_OUT)),
    'W_in_io': np.random.randn(D_IN, K_CORES, D_IO) * 0.25,
    'W_up': np.random.randn(K_CORES, D_IO, D_CORE) * np.sqrt(2.0 / D_IO) * 0.5,
    'b_up': np.zeros((K_CORES, D_CORE)),
    'W_down': np.random.randn(K_CORES, D_CORE, D_IO) * np.sqrt(2.0 / D_CORE) * 0.5,
    'b_down': np.zeros((K_CORES, D_IO)),
    'W_mix': np.eye(K_CORES) * 0.6 + np.random.randn(K_CORES, K_CORES) * 0.03,
    'W_io_out': np.random.randn(K_CORES, D_IO, D_OUT) * 0.25,
    'alpha': np.full((K_CORES,), -1.4),
}
m = {k: np.zeros_like(v) for k, v in params.items()}
v = {k: np.zeros_like(v) for k, v in params.items()}

def sample_gates(training=True):
    if training:
        u = np.random.uniform(1e-4, 1.0 - 1e-4, size=(K_CORES,))
        s = sigmoid((np.log(u) - np.log(1.0 - u) + params['alpha']) / BETA)
    else:
        s = sigmoid(params['alpha'] / BETA)
    s_bar = s * (ZETA - GAMMA) + GAMMA
    g = np.clip(s_bar, 0.0, 1.0)
    active_slope = ((s_bar > 0.0) & (s_bar < 1.0)).astype(float)
    ds_dalpha = (s * (1.0 - s) / BETA) * (ZETA - GAMMA) * active_slope
    return g, ds_dalpha

def forward_modular(Xb, training=False):
    g, ds_dalpha = sample_gates(training=training)
    z0 = np.einsum('bd,dko->bko', Xb, params['W_in_io'])
    z = z0.copy()
    cache = []
    for _ in range(T_STEPS):
        h_pre = np.einsum('bki,kih->bkh', z, params['W_up']) + params['b_up']
        h, dh = silu(h_pre)
        core_out = np.einsum('bkh,kho->bko', h, params['W_down']) + params['b_down']
        core_gated = core_out * g[None, :, None]
        z_next = z0 + np.einsum('kl,blo->bko', params['W_mix'], core_gated)
        cache.append((z, h, dh, core_out, core_gated))
        z = z_next
    y_pred = (Xb @ params['W_bypass'] + params['b_bypass']) + np.einsum('bko,kod,k->bd', z, params['W_io_out'], g)
    return y_pred, g, ds_dalpha, z, cache

def train_step_modular(Xb, yb, task_mask, step_idx, frozen_cores=None, lr=0.015):
    B = Xb.shape[0]
    y_pred, g, ds_dalpha, z_final, cache = forward_modular(Xb, training=True)
    diff = (y_pred - yb) * task_mask[None, :]
    dy = (2.0 / (B * np.sum(task_mask))) * diff

    grads = {k: np.zeros_like(val) for k, val in params.items()}
    grads['W_bypass'] = Xb.T @ dy
    grads['b_bypass'] = np.sum(dy, axis=0, keepdims=True)
    grads['W_io_out'] = np.einsum('bko,bd,k->kod', z_final, dy, g)
    dg = np.einsum('bko,bd,kod->k', z_final, dy, params['W_io_out'])
    dz = np.einsum('bd,kod,k->bko', dy, params['W_io_out'], g)

    for t in reversed(range(T_STEPS)):
        z_t, h, dh, core_out, core_gated = cache[t]
        grads['W_in_io'] += np.einsum('bd,bko->dko', Xb, dz)
        grads['W_mix'] += np.einsum('bko,blo->kl', dz, core_gated)
        dcore_gated = np.einsum('bko,kl->blo', dz, params['W_mix'])
        dg += np.sum(dcore_gated * core_out, axis=(0, 2))
        dcore_out = dcore_gated * g[None, :, None]
        grads['W_down'] += np.einsum('bkh,bko->kho', h, dcore_out)
        grads['b_down'] += np.sum(dcore_out, axis=0)
        dh_pre = np.einsum('bko,kho->bkh', dcore_out, params['W_down']) * dh
        grads['W_up'] += np.einsum('bki,bkh->kih', z_t, dh_pre)
        grads['b_up'] += np.sum(dh_pre, axis=0)
        dz = dz + np.einsum('bkh,kih->bki', dh_pre, params['W_up'])

    p_active = sigmoid(params['alpha'] - OFFSET)
    grads['alpha'] = dg * ds_dalpha + LAMBDA_L0 * p_active * (1.0 - p_active)

    if frozen_cores is not None:
        for k_idx in frozen_cores:
            grads['alpha'][k_idx] = 0.0
            grads['W_up'][k_idx] = 0.0
            grads['b_up'][k_idx] = 0.0
            grads['W_down'][k_idx] = 0.0
            grads['b_down'][k_idx] = 0.0
            grads['W_in_io'][:, k_idx, :] = 0.0
            grads['W_mix'][k_idx, :] = 0.0
        grads['W_io_out'][:, :, 0] = 0.0
        grads['W_bypass'][:, 0] = 0.0
        grads['b_bypass'][0, 0] = 0.0

    b1, b2, eps = 0.9, 0.999, 1e-8
    for k in params:
        active_grad_mask = (grads[k] != 0).astype(float)
        wd = (1e-4 * params[k] * active_grad_mask) if k != 'alpha' else 0.0
        m[k] = b1 * m[k] + (1 - b1) * grads[k]
        v[k] = b2 * v[k] + (1 - b2) * (grads[k] ** 2)
        m_hat = m[k] / (1 - b1 ** step_idx)
        v_hat = v[k] / (1 - b2 ** step_idx)
        params[k] -= lr * ((m_hat / (np.sqrt(v_hat) + eps)) * active_grad_mask + wd)
    params['alpha'] = np.maximum(params['alpha'], -1.75)

# --- 2. BASELINE: Standard Dense MLP (256 hidden units) ---
D_MLP = 256
mlp = {
    'W1': np.random.randn(D_IN, D_MLP) / np.sqrt(D_IN),
    'b1': np.zeros((1, D_MLP)),
    'W2': np.random.randn(D_MLP, D_OUT) / np.sqrt(D_MLP),
    'b2': np.zeros((1, D_OUT)),
}
m_mlp = {k: np.zeros_like(v) for k, v in mlp.items()}
v_mlp = {k: np.zeros_like(v) for k, v in mlp.items()}

def forward_mlp(Xb):
    h, dh = silu(Xb @ mlp['W1'] + mlp['b1'])
    return h @ mlp['W2'] + mlp['b2'], h, dh

def train_step_mlp(Xb, yb, task_mask, step_idx, lr=0.01):
    B = Xb.shape[0]
    y_pred, h, dh = forward_mlp(Xb)
    dy = (2.0 / (B * np.sum(task_mask))) * ((y_pred - yb) * task_mask[None, :])
    grads = {
        'W2': h.T @ dy,
        'b2': np.sum(dy, axis=0, keepdims=True),
        'W1': Xb.T @ ((dy @ mlp['W2'].T) * dh),
        'b1': np.sum((dy @ mlp['W2'].T) * dh, axis=0, keepdims=True),
    }
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k in mlp:
        m_mlp[k] = b1 * m_mlp[k] + (1 - b1) * grads[k]
        v_mlp[k] = b2 * v_mlp[k] + (1 - b2) * (grads[k] ** 2)
        mlp[k] -= lr * (m_mlp[k] / (1 - b1 ** step_idx)) / (np.sqrt(v_mlp[k] / (1 - b2 ** step_idx)) + eps)

print("=== PHASE 1: Task 1 Only ===")
step = 0
for epoch in range(1, 251):
    idx = np.random.permutation(len(X_tr))
    for i in range(0, len(X_tr), 100):
        step += 1
        train_step_modular(X_tr[idx[i:i+100]], Y_tr[idx[i:i+100]], np.array([1.0, 0.0]), step)
        train_step_mlp(X_tr[idx[i:i+100]], Y_tr[idx[i:i+100]], np.array([1.0, 0.0]), step)

ym1, gm1, _, _, _ = forward_modular(X_va, training=False)
yp1, _, _ = forward_mlp(X_va)
print(f"Modular Cores | Active: {np.sum(gm1>0.01)}/{K_CORES} {np.round(gm1,2)} | Task1 MSE: {np.mean((ym1[:,0]-Y_va[:,0])**2):.4f}")
print(f"Dense MLP     | Active: 100%     | Task1 MSE: {np.mean((yp1[:,0]-Y_va[:,0])**2):.4f}")

# Strict isolation on old head + old cores before Phase 2
phase1_cores = np.where(gm1 > 0.01)[0]
dormant_cores = np.where(gm1 <= 0.01)[0]
for j in dormant_cores:
    params['W_io_out'][j, :, 0] = 0.0       # New cores cannot corrupt Task 1 output head
    for k_old in phase1_cores:
        params['W_mix'][k_old, j] = 0.0     # New cores cannot corrupt Task 1 core bus

print("\n=== PHASE 2: Task 2 Arrives (No Task 1 Replay) ===")
for epoch in range(1, 251):
    idx = np.random.permutation(len(X_tr))
    for i in range(0, len(X_tr), 100):
        step += 1
        train_step_modular(X_tr[idx[i:i+100]], Y_tr[idx[i:i+100]], np.array([0.0, 1.0]), step, frozen_cores=phase1_cores)
        train_step_mlp(X_tr[idx[i:i+100]], Y_tr[idx[i:i+100]], np.array([0.0, 1.0]), step)

ym2, gm2, _, _, _ = forward_modular(X_va, training=False)
yp2, _, _ = forward_mlp(X_va)
print(f"Modular Cores | Active: {np.sum(gm2>0.01)}/{K_CORES} {np.round(gm2,2)} | Task1 MSE: {np.mean((ym2[:,0]-Y_va[:,0])**2):.4f} (Forgetting: {np.mean((ym2[:,0]-Y_va[:,0])**2)-np.mean((ym1[:,0]-Y_va[:,0])**2):+.4f}) | Task2 MSE: {np.mean((ym2[:,1]-Y_va[:,1])**2):.4f}")
print(f"Dense MLP     | Active: 100%     | Task1 MSE: {np.mean((yp2[:,0]-Y_va[:,0])**2):.4f} (Forgetting: {np.mean((yp2[:,0]-Y_va[:,0])**2)-np.mean((yp1[:,0]-Y_va[:,0])**2):+.4f}) | Task2 MSE: {np.mean((yp2[:,1]-Y_va[:,1])**2):.4f}")
