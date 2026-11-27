# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 13 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 7 — Part 0 (GPU, ~5 min): likelihood probe. Cell 6 used the DeepLog max-rank score.
#             Does a LIKELIHOOD score (mean next-event NLL per sequence) separate order-only
#             copies from their sources? Separates "the model did not learn order" from
#             "the max-rank score hides what the model learned" (decisive for BGL).
#           Part 1 (GPU): SUPERVISED sequence classifiers (trained with labels, like RF/LR),
#             semantic vs shuffled_fixed vs shuffled_session, 15 seeds, HDFS + BGL:
#               bilstm : bidirectional LSTM + attention pooling (LogRobust-style, learned embeddings)
#               trans  : Transformer encoder (same size as the attention arm), padding mask, mean pooling
#             Closes the supervision confound (RF/LR use labels, the next-event models do not).
#             Each final model also scores the Cell-6 order-only copies (does supervision use order?).
#             10 epochs, evaluated at epoch 5 and 10, threshold tuned on validation F1. Restart-safe.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
warnings.filterwarnings('ignore', message='.*enable_nested_tensor.*')

assert torch.cuda.is_available(), "No GPU -- connect the L4 runtime before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt')
NLL_CSV = os.path.join(REV_DIR, 'R2_07_nll_probe.csv')
RES_CSV = os.path.join(REV_DIR, 'R2_07_sup_results.csv')
EP_CSV = os.path.join(REV_DIR, 'R2_07_sup_epoch_log.csv')
PROBE_CSV = os.path.join(REV_DIR, 'R2_07_sup_order_probe.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
EVAL_EPOCHS, MAX_EPOCHS, BATCH, LR = (5, 10), 10, 512, 1e-3
PER_SESSION_SEED = 2027
N_SRC = {'HDFS': 5000, 'BGL': 2000}
PTYPES = ['adjacent_swap', 'reverse', 'random_shuffle']
COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'thr', 'val_f1', 'train_loss', 'secs']
EP_COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'train_loss']
KEY = ['dataset', 'arch', 'condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data helpers (identical to Cells 3-6) ----------------------------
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
    if cond == 'semantic':
        return X
    Y = np.zeros_like(X)
    for i in range(len(L)):
        l = int(L[i])
        order = master[master < l] if cond == 'shuffled_fixed' else rng.permutation(l)
        Y[i, :l] = X[i, :l][order]
    return Y

def apply_condition(D, cond, master):
    rng = np.random.RandomState(PER_SESSION_SEED)
    return {s: transform(D[s]['X'], D[s]['L'], cond, master, rng) for s in ['train', 'val', 'test']}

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

def novelty_masks(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    tr_exact = set(ex('train', i) for i in range(len(D['train']['y'])))
    tr_multi = set(x.tobytes() for x in D['train']['freq'])
    n = len(D['test']['y'])
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([ex('test', i) not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in D['test']['freq']])}

def prefix_masks(D):
    seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]
    uniq = {seq('train', i).tobytes() for i in np.where(D['train']['y'] == 0)[0]}
    pre = set()
    for b in uniq:
        a = np.frombuffer(b, dtype=np.int64)
        for k in range(1, len(a)): pre.add(a[:k].tobytes())
    yt = D['test']['y']; an, nm = yt == 1, yt == 0
    tp = np.array([seq('test', i).tobytes() in pre for i in range(len(yt))])
    return {'prefix_anoms': nm | (an & tp), 'other_anoms': nm | (an & ~tp)}

def make_pairs(D, n_src, seed):                    # identical to Cell 6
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
    return out

def tune_threshold(score, y):
    """Exact F1-optimal threshold for the rule score >= thr (same rule as Cell 2), vectorised."""
    order = np.argsort(-score, kind='mergesort'); s = score[order]; yy = y[order]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp, fp = tp[last], fp[last]
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(int(yy.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return float(s[last[i]]), float(f1[i])

def metrics(y, pred, score, mask):
    y, pred, score = y[mask], pred[mask], score[mask]
    n_anom, n_norm = int(y.sum()), int((y == 0).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    if n_anom > 0:
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    else:
        p = r = f1 = np.nan
    both = n_anom > 0 and n_norm > 0
    return dict(n=int(mask.sum()), n_anom=n_anom, precision=p, recall=r, f1=f1,
                fpr=fp / n_norm if n_norm else np.nan, fp=fp,
                auroc=roc_auc_score(y, score) if both else np.nan,
                auprc=average_precision_score(y, score) if both else np.nan)

def append_csv(path, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(path, mode='a', header=not os.path.exists(path), index=False)

# ---------------------------- next-event models (Cells 3-5) ----------------------------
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

def build_lm(arch, V):
    eos = arch.endswith('_eos'); n_out = V + 1 if eos else V; T = 101 if eos else 100
    m = DeepLogLSTM(V, n_out) if arch.startswith('lstm') else CausalSelfAttentionLogModel(V + 2, 16, 64, n_out, T)
    return m.to(dev), eos

@torch.no_grad()
def lm_scores(model, inp, tgt, bs=1024):
    """Returns (max-rank score, mean per-event negative log-likelihood) per sequence."""
    model.eval()
    mr = np.zeros(len(inp), dtype=np.int32); nll = np.zeros(len(inp), dtype=np.float64)
    for b in range(0, len(inp), bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1
        mr[b:b+bs] = torch.where(valid, rank, torch.zeros_like(rank)).max(1).values.cpu().numpy()
        ce = nn.functional.cross_entropy(lg.transpose(1, 2), t.clamp(min=0), reduction='none')
        nll[b:b+bs] = ((ce * valid).sum(1) / valid.sum(1)).cpu().numpy()
    return mr, nll

# ---------------------------- supervised sequence classifiers ----------------------------
class SupBiLSTM(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V + 1, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, 64, batch_first=True, bidirectional=True)
        self.att = nn.Linear(128, 1)
        self.out = nn.Linear(128, 1)
    def forward(self, x, L):
        T = x.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), L.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.lstm(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=T)
        mask = torch.arange(T, device=x.device)[None, :] < L[:, None]
        a = self.att(o).squeeze(-1).masked_fill(~mask, float('-inf'))
        w = torch.softmax(a, 1).unsqueeze(-1)
        return self.out((w * o).sum(1)).squeeze(-1)

class SupTransformer(nn.Module):
    def __init__(self, V, T=100):
        super().__init__()
        self.embedding = nn.Embedding(V + 1, 16, padding_idx=0)
        self.pos_embedding = nn.Embedding(T, 16)
        self.input_proj = nn.Linear(16, 64)
        layer = nn.TransformerEncoderLayer(d_model=64, nhead=2, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.out = nn.Linear(64, 1)
    def forward(self, x, L):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)[None, :].expand(B, T)
        h = self.input_proj(self.embedding(x) + self.pos_embedding(pos))
        pad = torch.arange(T, device=x.device)[None, :] >= L[:, None]
        h = self.transformer(h, src_key_padding_mask=pad)
        m = (~pad).unsqueeze(-1).float()
        return self.out((h * m).sum(1) / m.sum(1)).squeeze(-1)

@torch.no_grad()
def sup_scores(model, X, L, bs=2048):
    model.eval()
    out = np.zeros(len(X), dtype=np.float64)
    for b in range(0, len(X), bs):
        out[b:b+bs] = model(torch.from_numpy(X[b:b+bs]).to(dev), torch.from_numpy(L[b:b+bs]).to(dev)).float().cpu().numpy()
    return out

# ================================================================================
# load both datasets once
# ================================================================================
t_all = time.time()
DATA = {}
for ds in ['HDFS', 'BGL']:
    V, master, D = load_hdfs() if ds == 'HDFS' else load_bgl()
    for s in ['train', 'val', 'test']:
        assert D[s]['L'].min() >= 1, f"{ds} {s} has an empty sequence"
    masks = novelty_masks(D)
    if ds == 'HDFS': masks.update(prefix_masks(D))
    DATA[ds] = dict(V=V, master=master, D=D, masks=masks, pairs=make_pairs(D, N_SRC[ds], seed=31))
    print(f"{ds}: loaded | train {len(D['train']['y']):,} (anomalous {D['train']['y'].sum():,}) | "
          f"val {len(D['val']['y']):,} | test {len(D['test']['y']):,} | order-only pairs per type: "
          f"{[len(DATA[ds]['pairs'][p][2]) for p in PTYPES]}")

# ================================================================================
# PART 0 — likelihood probe on saved next-event checkpoints (epoch 20)
# ================================================================================
print("\n" + "=" * 120); print("PART 0 — order-only copies scored by mean NLL vs max-rank (epoch-20 checkpoints)"); print("=" * 120)
rows = []
for ds, archs in [('HDFS', ['lstm_eos', 'attn_eos']), ('BGL', ['lstm', 'attn'])]:
    V, master = DATA[ds]['V'], DATA[ds]['master']
    for arch in archs:
        for cond in ['semantic', 'shuffled_session']:
            rngS, rngM = np.random.RandomState(4001), np.random.RandomState(4002)
            arrays = {}
            for p in PTYPES:
                S, M, L = DATA[ds]['pairs'][p]
                build = lm_arrays_eos if arch.endswith('_eos') else lm_arrays
                arrays[p] = (build(transform(S, L, cond, master, rngS), L, V), build(transform(M, L, cond, master, rngM), L, V))
            for seed in SEEDS:
                ck = os.path.join(CKPT_DIR, f'{ds}_{arch}_{cond}_seed{seed}_ep20.pt')
                if not os.path.exists(ck): print("  MISSING", ck); continue
                model, eos = build_lm(arch, V); model.load_state_dict(torch.load(ck, map_location=dev))
                for p in PTYPES:
                    (si, st), (mi, mt) = arrays[p]
                    smr, snll = lm_scores(model, si, st); mmr, mnll = lm_scores(model, mi, mt)
                    y = np.r_[np.zeros(len(snll)), np.ones(len(mnll))]
                    rows.append(dict(dataset=ds, arch=arch, condition=cond, seed=seed, ptype=p,
                                     auroc_maxrank=roc_auc_score(y, np.r_[smr, mmr]),
                                     auroc_nll=roc_auc_score(y, np.r_[snll, mnll]),
                                     copy_nll_higher=float((mnll > snll).mean()),
                                     mean_nll_source=float(snll.mean()), mean_nll_copy=float(mnll.mean())))
                del model; torch.cuda.empty_cache()
nll = pd.DataFrame(rows); nll.to_csv(NLL_CSV, index=False)
print(nll.groupby(['dataset', 'arch', 'condition', 'ptype']).agg(
    models=('seed', 'nunique'), auroc_maxrank=('auroc_maxrank', 'mean'), auroc_nll=('auroc_nll', 'mean'),
    auroc_nll_sd=('auroc_nll', 'std'), copy_nll_higher=('copy_nll_higher', 'mean'),
    nll_source=('mean_nll_source', 'mean'), nll_copy=('mean_nll_copy', 'mean')).reset_index().round(4).to_string(index=False))
print(f"  Part 0 finished in {time.time() - t_all:.0f}s")

# ================================================================================
# PART 1 — supervised sequence classifiers
# ================================================================================
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    done = set(map(tuple, prev.loc[prev['epoch'] == max(EVAL_EPOCHS), KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)
for path in [EP_CSV, PROBE_CSV]:
    if os.path.exists(path):
        e = pd.read_csv(path)
        e[e[KEY].apply(tuple, axis=1).isin(done)].to_csv(path, index=False)
print("\n" + "=" * 120)
print(f"PART 1 — supervised sequence classifiers | runs already complete: {len(done)}")
print("=" * 120)

def run_one(ds, arch, cond, seed, C, pair_arrays):
    V = DATA[ds]['V']; D = DATA[ds]['D']; masks = DATA[ds]['masks']
    torch.manual_seed(seed); np.random.seed(seed)
    model = (SupBiLSTM(V) if arch == 'bilstm' else SupTransformer(V)).to(dev)
    ytr = D['train']['y']
    pos_weight = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xtr = torch.from_numpy(C['train']).to(dev); Ltr = torch.from_numpy(D['train']['L']).to(dev)
    Ytr = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    gen = torch.Generator().manual_seed(seed)
    n = len(ytr); t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xtr[idx], Ltr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        append_csv(EP_CSV, [dict(dataset=ds, arch=arch, condition=cond, seed=seed, epoch=ep, train_loss=tot / nb)], EP_COLS)
        if ep in EVAL_EPOCHS:
            vs = sup_scores(model, C['val'], D['val']['L']); ts = sup_scores(model, C['test'], D['test']['L'])
            thr, vf1 = tune_threshold(vs, D['val']['y']); pred = (ts >= thr).astype(int)
            out = []
            for sub, m in masks.items():
                r = {c: np.nan for c in COLS}
                r.update(dict(dataset=ds, arch=arch, condition=cond, seed=seed, epoch=ep, subset=sub,
                              **metrics(D['test']['y'], pred, ts, m), thr=thr, val_f1=vf1,
                              train_loss=tot / nb, secs=time.time() - t0))
                out.append(r)
            if ep == max(EVAL_EPOCHS):                   # probe written BEFORE the results row that marks the run done
                prow = []
                for p in PTYPES:
                    (Sx, Ls), (Mx, Lm) = pair_arrays[p]
                    ss = sup_scores(model, Sx, Ls); ms = sup_scores(model, Mx, Lm)
                    y = np.r_[np.zeros(len(ss)), np.ones(len(ms))]
                    prow.append(dict(dataset=ds, arch=arch, condition=cond, seed=seed, ptype=p,
                                     pair_auroc=roc_auc_score(y, np.r_[ss, ms]),
                                     detect_rate=float((ms >= thr).mean()), fpr_source=float((ss >= thr).mean())))
                pd.DataFrame(prow).to_csv(PROBE_CSV, mode='a', header=not os.path.exists(PROBE_CSV), index=False)
            np.savez_compressed(os.path.join(PRED_DIR, f'{ds}_sup_{arch}_{cond}_seed{seed}_ep{ep}.npz'),
                                val_scores=vs.astype(np.float32), test_scores=ts.astype(np.float32), thr=thr)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'{ds}_sup_{arch}_{cond}_seed{seed}_ep{ep}.pt'))
            append_csv(RES_CSV, out, COLS)
            f, nv = out[0], out[1]
            extra = (f" | recall prefix/other={out[3]['recall']:.3f}/{out[4]['recall']:.3f}" if ds == 'HDFS' else "")
            print(f"  {ds:4s} sup_{arch:6s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} P={f['precision']:.4f} "
                  f"R={f['recall']:.4f} FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f}{extra} | "
                  f"exact-novel F1={nv['f1']:.4f}  ({time.time()-t0:.0f}s)")
            if ds == 'HDFS' and arch == 'bilstm' and cond == 'semantic' and seed == 42 and ep == max(EVAL_EPOCHS):
                ok = f['f1'] >= 0.5
                print(f"    SANITY HDFS sup_bilstm semantic seed 42 ep{ep}: F1 >= 0.5 (RF reaches 0.997): {'PASS' if ok else 'FAIL'}")
                if not ok: raise SystemExit("STOP: supervised classifier is not learning -- paste output back.")
    del model, opt, Xtr, Ltr, Ytr; torch.cuda.empty_cache()

QUEUE = ([('HDFS', 'bilstm', c) for c in CONDITIONS] + [('BGL', 'bilstm', c) for c in CONDITIONS] +
         [('BGL', 'trans', c) for c in CONDITIONS] + [('HDFS', 'trans', c) for c in CONDITIONS])
for ds, arch, cond in QUEUE:
    todo = [s for s in SEEDS if (ds, arch, cond, s) not in done]
    if not todo: continue
    V, master, D = DATA[ds]['V'], DATA[ds]['master'], DATA[ds]['D']
    C = apply_condition(D, cond, master)
    rngS, rngM = np.random.RandomState(4001), np.random.RandomState(4002)
    pair_arrays = {}
    for p in PTYPES:
        S, M, L = DATA[ds]['pairs'][p]
        pair_arrays[p] = ((transform(S, L, cond, master, rngS), L), (transform(M, L, cond, master, rngM), L))
    print(f"-- {ds} sup_{arch} {cond}: train={C['train'].shape} (labelled, incl. anomalies), seeds to run={len(todo)}")
    for seed in todo:
        run_one(ds, arch, cond, seed, C, pair_arrays)
        done.add((ds, arch, cond, seed))
    del C; torch.cuda.empty_cache()

# ================================================================================
# SUMMARY
# ================================================================================
res = pd.read_csv(RES_CSV)
summ = (res[res.subset.isin(['full', 'exact_novel', 'prefix_anoms', 'other_anoms'])]
        .groupby(['dataset', 'arch', 'condition', 'epoch', 'subset'])
        .agg(runs=('seed', 'nunique'), n_anom=('n_anom', 'first'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
             precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean'),
             auroc=('auroc', 'mean'), auprc=('auprc', 'mean')).reset_index())
summ.to_csv(os.path.join(REV_DIR, 'R2_07_sup_summary.csv'), index=False)
print("\n" + "=" * 120); print("SUMMARY — supervised sequence classifiers (mean over seeds)"); print("=" * 120)
print(summ.round(4).to_string(index=False))
pr = pd.read_csv(PROBE_CSV)
print("\nOrder-only copies scored by the final supervised models (pair AUROC 0.5 = order not used):")
print(pr.groupby(['dataset', 'arch', 'condition', 'ptype']).agg(
    models=('seed', 'nunique'), pair_auroc=('pair_auroc', 'mean'), auroc_sd=('pair_auroc', 'std'),
    detect_rate=('detect_rate', 'mean'), fpr_source=('fpr_source', 'mean')).reset_index().round(4).to_string(index=False))
print(f"\nTotal time {time.time() - t_all:.0f}s")
