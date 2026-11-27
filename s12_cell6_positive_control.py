# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 12 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 6 — POSITIVE CONTROL: can each trained model detect ORDER-ONLY anomalies?
#   Normal test sessions/windows are re-ordered so that the event multiset and length stay
#   identical but the order is one never seen among normal training sequences:
#     adjacent_swap  : swap one adjacent pair of different events (smallest possible change)
#     reverse        : reverse the whole sequence
#     random_shuffle : random permutation of the sequence
#   Every saved checkpoint (Cells 3-5: LSTM, LSTM+EOS, attention, attention+EOS; 3 conditions;
#   15 seeds; epochs 5 and 20) scores the sources and their re-ordered copies through the same
#   input pipeline it was trained with. Count-based detectors (RF, LR, PCA, IF) receive
#   identical count vectors for source and copy, so they cannot separate them by construction.
#   Reading: a model that uses order separates copy from source (pair AUROC well above 0.5);
#   a model that ignores order stays at 0.5.  No training -- inference only.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore', message='.*enable_nested_tensor.*')

assert torch.cuda.is_available(), "No GPU -- connect the L4 runtime before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt')
OUT_CSV = os.path.join(REV_DIR, 'R2_06_positive_control.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
EPOCHS = (5, 20)
PER_SESSION_SEED = 2027
N_SRC = {'HDFS': 5000, 'BGL': 2000}
PTYPES = ['adjacent_swap', 'reverse', 'random_shuffle']
ARCHS = {'HDFS': ['lstm', 'lstm_eos', 'attn', 'attn_eos'], 'BGL': ['lstm', 'attn']}
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data helpers (identical to Cells 3-5) ----------------------------
def load_hdfs():
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
        pk = pickle.load(f)
    D = {}
    for s in ['train', 'val', 'test']:
        r = pk['representations'][s]
        D[s] = dict(X=r['ordered'].astype(np.int64), L=r['seq_lengths'].astype(np.int64),
                    y=np.asarray(r['labels']).astype(int), freq=r['freq'].astype(np.float32))
    return 45, np.asarray(pk['master_permutation']), D

def load_bgl():
    parts = [pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']]
    w = pd.concat(parts, ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
    w['chunk'] = pd.cut(w.index, bins=10, labels=False)
    D = {}
    for s, ch in {'train': (0, 2, 3, 4, 5, 6, 9), 'val': (1,), 'test': (7, 8)}.items():
        d = w[w['chunk'].isin(ch)].reset_index(drop=True)
        n = len(d); X = np.zeros((n, 100), dtype=np.int64); L = np.zeros(n, dtype=np.int64)
        for i, q in enumerate(d['template_seq'].values):
            a = np.asarray(q[:100], dtype=np.int64); X[i, :len(a)] = a; L[i] = len(a)
        freq = np.stack([np.bincount(X[i, :L[i]] - 1, minlength=527) for i in range(n)]).astype(np.float32)
        D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int), freq=freq)
    assert tuple(len(D[s]['y']) for s in ['train', 'val', 'test']) == (33236, 4748, 9496)
    return 527, np.random.RandomState(2026).permutation(100), D

def transform(X, L, cond, master, rng):
    """Same per-condition input transform as apply_condition in Cells 3-5."""
    if cond == 'semantic':
        return X
    Y = np.zeros_like(X)
    for i in range(len(L)):
        l = int(L[i])
        order = master[master < l] if cond == 'shuffled_fixed' else rng.permutation(l)
        Y[i, :l] = X[i, :l][order]
    return Y

def apply_condition_test(D, cond, master):
    """Exact Cell 3-5 transform of the TEST split (rng consumed train -> val -> test)."""
    rng = np.random.RandomState(PER_SESSION_SEED)
    out = None
    for s in ['train', 'val', 'test']:
        Y = transform(D[s]['X'], D[s]['L'], cond, master, rng)
        if s == 'test': out = Y
    return out

def lm_arrays(X, L, V):
    pos = np.arange(X.shape[1])[None, :]
    valid = pos < L[:, None]
    inp = np.zeros_like(X); inp[:, 0] = V + 1; inp[:, 1:] = X[:, :-1]
    return np.where(valid, inp, 0), np.where(valid, X - 1, -100)

def lm_arrays_eos(X, L, V):
    n, T = X.shape
    pos = np.arange(T + 1)[None, :]
    inp = np.zeros((n, T + 1), np.int64); inp[:, 0] = V + 1; inp[:, 1:] = X
    inp = np.where(pos <= L[:, None], inp, 0)
    Xp = np.concatenate([X, np.zeros((n, 1), np.int64)], 1)
    tgt = np.where(pos < L[:, None], Xp - 1, np.where(pos == L[:, None], V, -100))
    return inp, tgt

# ---------------------------- models (identical to Cells 3-5) ----------------------------
class DeepLogLSTM(nn.Module):
    def __init__(self, V, n_out):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, n_out)
    def forward(self, x):
        o, _ = self.lstm(self.emb(x)); return self.fc(o)

class CausalSelfAttentionLogModel(nn.Module):
    def __init__(self, vocab_size_input, embed_dim, hidden_dim, num_classes, max_len,
                 pad_idx=0, n_heads=2, n_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size_input, embed_dim, padding_idx=pad_idx)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.input_proj = nn.Linear(embed_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 2,
            batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        emb = self.embedding(x) + self.pos_embedding(positions)
        h = self.input_proj(emb)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
        out = self.transformer(h, mask=causal_mask)
        return self.fc(out)

def build_model(arch, V):
    eos = arch.endswith('_eos'); n_out = V + 1 if eos else V; T = 101 if eos else 100
    m = DeepLogLSTM(V, n_out) if arch.startswith('lstm') else CausalSelfAttentionLogModel(V + 2, 16, 64, n_out, T)
    return m.to(dev), eos, n_out

@torch.no_grad()
def scores_of(model, inp, tgt, bs=1024):
    model.eval()
    out = np.zeros(len(inp), dtype=np.int32)
    for b in range(0, len(inp), bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1
        out[b:b+bs] = torch.where(valid, rank, torch.zeros_like(rank)).max(1).values.cpu().numpy()
    return out

# ---------------------------- order-only perturbations ----------------------------
def make_pairs(D, n_src, seed):
    """Sources: normal TEST sequences with >=2 distinct events. Copies: same multiset and length,
    an order that differs from the source and never occurs among normal TRAIN sequences."""
    rng = np.random.RandomState(seed)
    seen = {D['train']['X'][i, :D['train']['L'][i]].tobytes() for i in np.where(D['train']['y'] == 0)[0]}
    Xt, Lt, yt = D['test']['X'], D['test']['L'], D['test']['y']
    cand = [i for i in np.where(yt == 0)[0] if len(np.unique(Xt[i, :Lt[i]])) >= 2]
    rng.shuffle(cand)
    pairs = {p: [] for p in PTYPES}
    for i in cand:
        if all(len(pairs[p]) >= n_src for p in PTYPES): break
        s = Xt[i, :Lt[i]]
        for p in PTYPES:
            if len(pairs[p]) >= n_src: continue
            c = None
            if p == 'reverse':
                c = s[::-1].copy()
            elif p == 'adjacent_swap':
                pos = np.where(s[:-1] != s[1:])[0]; rng.shuffle(pos)
                for j in pos[:10]:
                    t = s.copy(); t[j], t[j + 1] = t[j + 1], t[j]
                    if t.tobytes() not in seen: c = t; break
            else:
                for _ in range(20):
                    t = s[rng.permutation(len(s))]
                    if not np.array_equal(t, s) and t.tobytes() not in seen: c = t; break
            if c is not None and not np.array_equal(c, s) and c.tobytes() not in seen:
                pairs[p].append((i, c))
    out = {}
    for p in PTYPES:
        idx = np.array([i for i, _ in pairs[p]], dtype=np.int64)
        S = Xt[idx].copy(); L = Lt[idx].copy(); M = np.zeros_like(S)
        for k, (_, c) in enumerate(pairs[p]): M[k, :len(c)] = c
        out[p] = (S, M, L)
    return out, seen

# ================================================================================
t_all = time.time()
rows = []
for dataset in ['HDFS', 'BGL']:
    t0 = time.time()
    V, master, D = load_hdfs() if dataset == 'HDFS' else load_bgl()
    pairs, seen = make_pairs(D, N_SRC[dataset], seed=31)
    print("\n" + "=" * 120); print(f"{dataset}: V={V} | order-only copies of normal test sequences"); print("=" * 120)
    ok_all = True
    for p in PTYPES:
        S, M, L = pairs[p]
        same_ms = all(np.array_equal(np.sort(S[k, :L[k]]), np.sort(M[k, :L[k]])) for k in range(len(L)))
        same_cnt = all(np.array_equal(np.bincount(S[k, :L[k]], minlength=V + 1), np.bincount(M[k, :L[k]], minlength=V + 1))
                       for k in range(len(L)))
        differ = all(not np.array_equal(S[k, :L[k]], M[k, :L[k]]) for k in range(len(L)))
        unseen = all(M[k, :L[k]].tobytes() not in seen for k in range(len(L)))
        pads = bool((M[np.arange(M.shape[1])[None, :] >= L[:, None]] == 0).all())
        ok = same_ms and same_cnt and differ and unseen and pads
        ok_all &= ok
        print(f"  {p:15s}: pairs={len(L):,} | median length {np.median(L):.0f} | same multiset & counts={same_ms and same_cnt} "
              f"| order differs={differ} | copy unseen in normal train={unseen} | GATE {'PASS' if ok else 'FAIL'}")
    if not ok_all: raise SystemExit("STOP: perturbation gate failed -- paste output back.")
    print("  Count-based detectors (RF, LR, PCA, IF) receive identical count vectors for every pair, "
          "so their pair AUROC is 0.5 and detection rate equals false-positive rate by construction.")

    # pipeline gate: re-score the real test set with seed-42 epoch-20 semantic checkpoints and
    # compare with the scores saved during training
    Xte, Lte = D['test']['X'], D['test']['L']
    for arch in ARCHS[dataset]:
        model, eos, n_out = build_model(arch, V)
        tag = f'{dataset}_{arch}_semantic_seed42_ep20'
        model.load_state_dict(torch.load(os.path.join(CKPT_DIR, tag + '.pt'), map_location=dev))
        inp, tgt = (lm_arrays_eos if eos else lm_arrays)(Xte, Lte, V)
        rs = scores_of(model, inp, tgt)
        saved = np.load(os.path.join(PRED_DIR, tag + '.npz'))['test_scores'].astype(int)
        agree = float((rs == saved).mean())
        print(f"  GATE reload {tag}: re-scored test set matches saved scores for {agree:.4%} of sessions: "
              f"{'PASS' if agree >= 0.999 else 'FAIL'}")
        if agree < 0.999: raise SystemExit("STOP: checkpoint reload does not reproduce saved scores -- paste output back.")
        del model; torch.cuda.empty_cache()

    for arch in ARCHS[dataset]:
        for cond in CONDITIONS:
            # same test-time transform as training; shuffled_session uses independent draws for sources and copies
            rngS, rngM = np.random.RandomState(4001), np.random.RandomState(4002)
            arrays = {}
            for p in PTYPES:
                S, M, L = pairs[p]
                St = transform(S, L, cond, master, rngS); Mt = transform(M, L, cond, master, rngM)
                arrays[p] = ((lm_arrays_eos if arch.endswith('_eos') else lm_arrays)(St, L, V),
                             (lm_arrays_eos if arch.endswith('_eos') else lm_arrays)(Mt, L, V))
            for ep in EPOCHS:
                for seed in SEEDS:
                    tag = f'{dataset}_{arch}_{cond}_seed{seed}_ep{ep}'
                    ck = os.path.join(CKPT_DIR, tag + '.pt')
                    if not os.path.exists(ck):
                        print(f"  MISSING checkpoint {tag}"); continue
                    model, eos, n_out = build_model(arch, V)
                    model.load_state_dict(torch.load(ck, map_location=dev))
                    K = int(np.load(os.path.join(PRED_DIR, tag + '.npz'))['K'])
                    for p in PTYPES:
                        (si, st), (mi, mt) = arrays[p]
                        ss, ms = scores_of(model, si, st), scores_of(model, mi, mt)
                        y = np.r_[np.zeros(len(ss)), np.ones(len(ms))]
                        rows.append(dict(dataset=dataset, arch=arch, condition=cond, epoch=ep, seed=seed, ptype=p,
                                         pairs=len(ss), K=K, detect_rate=float((ms > K).mean()),
                                         fpr_source=float((ss > K).mean()),
                                         pair_auroc=roc_auc_score(y, np.r_[ss, ms]),
                                         copy_higher=float((ms > ss).mean()), copy_lower=float((ms < ss).mean())))
                    del model; torch.cuda.empty_cache()
            g = pd.DataFrame([r for r in rows if r['dataset'] == dataset and r['arch'] == arch and r['condition'] == cond])
            if len(g):
                msg = " | ".join(f"{p}: AUROC {g[(g.ptype == p) & (g.epoch == 20)].pair_auroc.mean():.3f} "
                                 f"det {g[(g.ptype == p) & (g.epoch == 20)].detect_rate.mean():.3f}" for p in PTYPES)
                print(f"  {dataset} {arch:8s} {cond:16s} ep20 (mean of {g[g.epoch == 20].seed.nunique()} seeds): {msg}")
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"  {dataset} finished in {time.time() - t0:.0f}s")

res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False)
summ = (res.groupby(['dataset', 'arch', 'condition', 'epoch', 'ptype'])
           .agg(models=('seed', 'nunique'), pairs=('pairs', 'first'),
                pair_auroc=('pair_auroc', 'mean'), auroc_sd=('pair_auroc', 'std'),
                detect_rate=('detect_rate', 'mean'), fpr_source=('fpr_source', 'mean'),
                copy_higher=('copy_higher', 'mean'), copy_lower=('copy_lower', 'mean'))
           .reset_index())
summ.to_csv(os.path.join(REV_DIR, 'R2_06_positive_control_summary.csv'), index=False)
print("\n" + "=" * 120); print("SUMMARY — order-only anomalies (pair AUROC 0.5 = order ignored)"); print("=" * 120)
print(summ.round(4).to_string(index=False))
print(f"\nTotal time {time.time() - t_all:.0f}s")
