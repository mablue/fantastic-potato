import numpy as np
from PIL import Image, ImageDraw, ImageFont

np.random.seed(42)

font_paths = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
]
fonts = [ImageFont.truetype(fp, size=np.random.choice([12, 13, 14])) for fp in font_paths]

def render_digit(d, n_samples):
    imgs = []
    for _ in range(n_samples):
        img = Image.new('L', (20, 20), 0)
        draw = ImageDraw.Draw(img)
        f = fonts[np.random.randint(len(fonts))]
        dx, dy = np.random.randint(-2, 3), np.random.randint(-2, 3)
        draw.text((5 + dx, 2 + dy), str(d), fill=255, font=f)
        angle = np.random.uniform(-18, 18)
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
        img = img.crop((2, 2, 18, 18))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr += np.random.normal(0, 0.10, size=arr.shape).astype(np.float32)
        arr = np.clip(arr, 0.0, 1.0)
        imgs.append(arr.flatten())
    return np.array(imgs)

X_tr_list, y_tr_list, X_te_list, y_te_list = [], [], [], []
for d in range(10):
    X_tr_list.append(render_digit(d, 220))
    y_tr_list.append(np.full(220, d))
    X_te_list.append(render_digit(d, 80))
    y_te_list.append(np.full(80, d))

X_tr = (np.vstack(X_tr_list) - 0.25) / 0.35
y_tr = np.concatenate(y_tr_list)
X_te = (np.vstack(X_te_list) - 0.25) / 0.35
y_te = np.concatenate(y_te_list)

D_IN = 256
N_CLASSES = 10
K_CORES = 15   # Exactly 3 cores max per task across 5 tasks
D_CORE = 96
D_IO = 12
T_STEPS = 2

BETA = 2.0 / 3.0
GAMMA = -0.1
ZETA = 1.1
OFFSET = BETA * np.log(-GAMMA / ZETA)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))

def silu(z):
    s = sigmoid(z)
    return z * s, s + z * s * (1.0 - s)

def softmax(logits):
    mx = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - mx)
    return e / np.sum(e, axis=-1, keepdims=True)

params = {
    'W_in_io': np.random.randn(D_IN, K_CORES, D_IO) / np.sqrt(D_IN),
    'W_up': np.random.randn(K_CORES, D_IO, D_CORE) / np.sqrt(D_IO),
    'b_up': np.zeros((K_CORES, D_CORE)),
    'W_down': np.random.randn(K_CORES, D_CORE, D_IO) / np.sqrt(D_CORE),
    'b_down': np.zeros((K_CORES, D_IO)),
    'W_mix': np.eye(K_CORES) * 0.6 + np.random.randn(K_CORES, K_CORES) * 0.02,
    'W_io_out': np.random.randn(K_CORES, D_IO, N_CLASSES) / np.sqrt(K_CORES * D_IO),
    'alpha': np.full((K_CORES,), -1.35),
}

frozen_cores = np.zeros(K_CORES, dtype=bool)
frozen_heads = np.zeros(N_CLASSES, dtype=bool)
mix_mask = np.ones((K_CORES, K_CORES))
out_mask = np.ones((K_CORES, D_IO, N_CLASSES))

def sample_gates(allowed_new_mask, training=True):
    if training:
        u = np.random.uniform(1e-4, 1.0 - 1e-4, size=(K_CORES,))
        s = sigmoid((np.log(u) - np.log(1.0 - u) + params['alpha']) / BETA)
    else:
        s = sigmoid(params['alpha'] / BETA)
    s_bar = s * (ZETA - GAMMA) + GAMMA
    g = np.clip(s_bar, 0.0, 1.0)
    slope = ((s_bar > 0.0) & (s_bar < 1.0)).astype(float)
    ds = (s * (1.0 - s) / BETA) * (ZETA - GAMMA) * slope
    if training:
        g_exec = np.maximum(g, 0.03 * allowed_new_mask.astype(float))
        # Mask out reserved dormant cores not recruited for this task
        reserved = (~frozen_cores) & (~allowed_new_mask)
        g_exec[reserved] = 0.0
    else:
        g_exec = g
    return g, g_exec, ds

def forward_mod(Xb, allowed_new_mask, training=False):
    g, g_exec, ds = sample_gates(allowed_new_mask, training=training)
    z0 = np.einsum('bd,dko->bko', Xb, params['W_in_io'])
    z = z0.copy()
    cache = []
    W_mix_eff = params['W_mix'] * mix_mask
    for _ in range(T_STEPS):
        h, dh = silu(np.einsum('bki,kih->bkh', z, params['W_up']) + params['b_up'])
        co = np.einsum('bkh,kho->bko', h, params['W_down']) + params['b_down']
        cg = co * g_exec[None, :, None]
        z = z0 + np.einsum('kl,blo->bko', W_mix_eff, cg)
        cache.append((z, h, dh, co, cg))
    W_out_eff = params['W_io_out'] * out_mask
    logits = np.einsum('bko,koc,k->bc', z, W_out_eff, g_exec)
    return logits, g, g_exec, ds, z, cache, W_mix_eff, W_out_eff

def step_mod(Xb, yb, cls, allowed_new_mask, adam_m, adam_v, step_idx, lr=0.006):
    B = Xb.shape[0]
    logits, g, g_exec, ds, z_fin, cache, W_mix_eff, W_out_eff = forward_mod(Xb, allowed_new_mask, training=True)
    sub = logits[:, cls]
    probs = softmax(sub)
    y_loc = (yb == cls[1]).astype(int)
    oh = np.zeros_like(probs)
    oh[np.arange(B), y_loc] = 1.0
    dlog = np.zeros_like(logits)
    dlog[:, cls] = (probs - oh) / B

    grads = {k: np.zeros_like(val) for k, val in params.items()}
    grads['W_io_out'] = np.einsum('bko,bc,k->koc', z_fin, dlog, g_exec) * out_mask
    dg = np.einsum('bko,bc,koc->k', z_fin, dlog, W_out_eff)
    dz = np.einsum('bc,koc,k->bko', dlog, W_out_eff, g_exec)

    for t in reversed(range(T_STEPS)):
        z_t, h, dh, co, cg = cache[t]
        grads['W_in_io'] += np.einsum('bd,bko->dko', Xb, dz)
        grads['W_mix'] += np.einsum('bko,blo->kl', dz, cg) * mix_mask
        dcg = np.einsum('bko,kl->blo', dz, W_mix_eff)
        dg += np.sum(dcg * co, axis=(0, 2))
        dco = dcg * g_exec[None, :, None]
        grads['W_down'] += np.einsum('bkh,bko->kho', h, dco)
        grads['b_down'] += np.sum(dco, axis=0)
        dhp = np.einsum('bko,kho->bkh', dco, params['W_down']) * dh
        grads['W_up'] += np.einsum('bki,bkh->kih', z_t, dhp)
        grads['b_up'] += np.sum(dhp, axis=0)
        dz = dz + np.einsum('bkh,kih->bki', dhp, params['W_up'])

    p_act = sigmoid(params['alpha'] - OFFSET)
    grads['alpha'] = dg * ds + 0.0005 * p_act * (1.0 - p_act)

    inactive_mask = frozen_cores | (~allowed_new_mask)
    if inactive_mask.any():
        grads['alpha'][inactive_mask] = 0.0
        grads['W_up'][inactive_mask] = 0.0
        grads['b_up'][inactive_mask] = 0.0
        grads['W_down'][inactive_mask] = 0.0
        grads['b_down'][inactive_mask] = 0.0
        grads['W_in_io'][:, inactive_mask, :] = 0.0
        grads['W_mix'][inactive_mask, :] = 0.0
    if frozen_heads.any():
        grads['W_io_out'][:, :, frozen_heads] = 0.0

    b1, b2, eps = 0.9, 0.999, 1e-8
    for k in params:
        mg = (grads[k] != 0).astype(float)
        adam_m[k] = b1 * adam_m[k] + (1 - b1) * grads[k]
        adam_v[k] = b2 * adam_v[k] + (1 - b2) * (grads[k] ** 2)
        mh = adam_m[k] / (1 - b1 ** step_idx)
        vh = adam_v[k] / (1 - b2 ** step_idx)
        params[k] -= lr * ((mh / (np.sqrt(vh) + eps)) * mg)
    params['alpha'] = np.clip(params['alpha'], -1.70, 4.0)

mlp = {
    'W1': np.random.randn(D_IN, 256) / np.sqrt(D_IN), 'b1': np.zeros((1, 256)),
    'W2': np.random.randn(256, N_CLASSES) / np.sqrt(256), 'b2': np.zeros((1, N_CLASSES)),
}
mm = {k: np.zeros_like(v) for k, v in mlp.items()}
vm = {k: np.zeros_like(v) for k, v in mlp.items()}

def step_mlp(Xb, yb, cls, step_idx, lr=0.002):
    B = Xb.shape[0]
    h, dh = silu(Xb @ mlp['W1'] + mlp['b1'])
    logits = h @ mlp['W2'] + mlp['b2']
    probs = softmax(logits[:, cls])
    y_loc = (yb == cls[1]).astype(int)
    oh = np.zeros_like(probs)
    oh[np.arange(B), y_loc] = 1.0
    dlog = np.zeros_like(logits)
    dlog[:, cls] = (probs - oh) / B
    grads = {'W2': h.T @ dlog, 'b2': np.sum(dlog, axis=0, keepdims=True),
             'W1': Xb.T @ ((dlog @ mlp['W2'].T) * dh), 'b1': np.sum((dlog @ mlp['W2'].T) * dh, axis=0, keepdims=True)}
    for k in mlp:
        mm[k] = 0.9 * mm[k] + 0.1 * grads[k]
        vm[k] = 0.999 * vm[k] + 0.001 * (grads[k] ** 2)
        mlp[k] -= lr * (mm[k] / (1 - 0.9 ** step_idx)) / (np.sqrt(vm[k] / (1 - 0.999 ** step_idx)) + 1e-8)

tasks = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
mlp_step = 0

for tid, cls in enumerate(tasks):
    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    mod_step = 0
    tr_idx = np.where(np.isin(y_tr, cls))[0]

    # Phase A (3 epochs): all dormant cores compete under L0
    allowed_new = ~frozen_cores
    for epoch in range(28):
        if epoch == 3:
            # Cap awakening to Top-3 most-demanded cores for this task, preserve rest!
            dormant_ids = np.where(~frozen_cores)[0]
            top3 = dormant_ids[np.argsort(params['alpha'][dormant_ids])[-3:]]
            allowed_new = np.zeros(K_CORES, dtype=bool)
            allowed_new[top3] = True
            rest = (~frozen_cores) & (~allowed_new)
            params['alpha'][rest] = -1.35

        p = np.random.permutation(tr_idx)
        for i in range(0, len(p), 64):
            mod_step += 1
            mlp_step += 1
            step_mod(X_tr[p[i:i+64]], y_tr[p[i:i+64]], cls, allowed_new, adam_m, adam_v, mod_step)
            step_mlp(X_tr[p[i:i+64]], y_tr[p[i:i+64]], cls, mlp_step)

    _, g_eval, _, _, _, _, _, _ = forward_mod(X_te[:10], allowed_new, training=False)
    frozen_cores |= (g_eval > 0.05)
    for c in cls:
        frozen_heads[c] = True
    dormant = ~frozen_cores
    for ko in np.where(frozen_cores)[0]:
        mix_mask[ko, dormant] = 0.0
    out_mask[np.ix_(dormant, np.arange(D_IO), frozen_heads)] = 0.0
    params['alpha'][dormant] = -1.35

    mod_accs, mlp_accs = [], []
    for i in range(tid + 1):
        ci = tasks[i]
        idx_i = np.where(np.isin(y_te, ci))[0]
        lm = forward_mod(X_te[idx_i], allowed_new, training=False)[0][:, ci]
        lp = (silu(X_te[idx_i] @ mlp['W1'] + mlp['b1'])[0] @ mlp['W2'] + mlp['b2'])[:, ci]
        yi = (y_te[idx_i] == ci[1]).astype(int)
        mod_accs.append(round(float(100.0 * np.mean(np.argmax(lm, -1) == yi)), 1))
        mlp_accs.append(round(float(100.0 * np.mean(np.argmax(lp, -1) == yi)), 1))

    active_k = int(np.sum(g_eval > 0.05))
    print(f"Task {tid+1} {cls} | Modular ({active_k:2d}/15): {mod_accs} Avg={np.mean(mod_accs):.1f}% | MLP: {mlp_accs} Avg={np.mean(mlp_accs):.1f}%owe