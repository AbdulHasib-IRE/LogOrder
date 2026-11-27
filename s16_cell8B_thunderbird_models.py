# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 16 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 8B — THUNDERBIRD: every arm of the study on the third dataset (L4 GPU runtime).
#   Data   : Cell 8A output (first 10M lines, Drain3 0.4, 100-line windows, BGL chunk split),
#            used exactly as saved -- no re-parsing, no change to the split.
#   Stage 1: order-free baselines on count vectors, Cell 2 settings unchanged:
#            RF (15 seeds), LR, scaled LR, Isolation Forest (15 seeds), PCA residual.
#   Stage 2: next-event models (Cells 3 and 5): LSTM and causal attention, 3 conditions x 15 seeds,
#            normal-only training, 20 epochs, evaluated at epoch 5 and 20, K tuned on validation F1.
#            Windows all have length 100, so no end-of-session token is needed (as for BGL).
#   Stage 3: supervised sequence classifiers (Cell 7): BiLSTM and Transformer, 3 conditions x 15 seeds,
#            10 epochs, evaluated at epoch 5 and 10, threshold tuned on validation F1.
#   Stage 4: positive control (Cells 6-7): order-only copies of normal test windows scored by every
#            final checkpoint (next-event: max-rank and mean NLL; supervised: logit).
#   Restart-safe: finished runs are skipped; run the cell again after any disconnect.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, json, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
warnings.filterwarnings('ignore', message='.*enable_nested_tensor.*')

assert torch.cuda.is_available(), "No GPU -- connect the L4 runtime before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds'); os.makedirs(PRED_DIR, exist_ok=True)
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt'); os.makedirs(CKPT_DIR, exist_ok=True)
BASE_PRED = os.path.join(REV_DIR, 'preds'); os.makedirs(BASE_PRED, exist_ok=True)
BASE_CSV = os.path.join(REV_DIR, 'R2_08_tb_baselines.csv')
NN_CSV = os.path.join(REV_DIR, 'R2_08_tb_neural.csv')
EP_CSV = os.path.join(REV_DIR, 'R2_08_tb_epoch_log.csv')
PC_CSV = os.path.join(REV_DIR, 'R2_08_tb_positive_control.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
PER_SESSION_SEED = 2027
BATCH, LR = 512, 1e-3
LM_EPOCHS, SUP_EPOCHS = (5, 20), (5, 10)
PTYPES = ['adjacent_swap', 'reverse', 'random_shuffle']
BCOLS = ['dataset', 'arm', 'seed', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1', 'fpr', 'fp',
         'auroc', 'auprc', 'secs', 'val_f1', 'threshold', 'n_components']
NCOLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
         'fpr', 'fp', 'auroc', 'auprc', 'K', 'thr', 'val_f1', 'val_loss', 'train_loss', 'secs']
KEY = ['dataset', 'arch', 'condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data ----------------------------
meta = json.load(open(os.path.join(TB_DIR, 'tb_meta.json')))
V = int(meta['V'])
D = {}
for s in ['train', 'val', 'test']:
    d = pd.read_pickle(os.path.join(TB_DIR, f'tb_sessions_{s}.pkl')).sort_values('start_line_idx').reset_index(drop=True)
    n = len(d); X = np.zeros((n, 100), dtype=np.int64); L = np.zeros(n, dtype=np.int64)
    for i, q in enumerate(d['template_seq'].values):
        a = np.asarray(q[:100], dtype=np.int64); X[i, :len(a)] = a; L[i] = len(a)
    freq = np.zeros((n, V), dtype=np.float32)
    rr, cc = np.nonzero(X > 0)
    np.add.at(freq, (rr, X[rr, cc] - 1), 1)                  # event counts per window (order-free view)
    D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int), freq=freq)
sizes = tuple((len(D[s]['y']), int(D[s]['y'].sum())) for s in ['train', 'val', 'test'])
ok = sizes == tuple(tuple(meta['split_counts'][s]) for s in ['train', 'val', 'test']) and int(D['train']['X'].max()) <= V
print(f"Thunderbird: V={V:,} | (windows, anomalous) train/val/test = {sizes} | min length {min(D[s]['L'].min() for s in D)}")
print(f"GATE data matches Cell 8A meta: {'PASS' if ok else 'FAIL'}")
if not ok: raise SystemExit("STOP: Thunderbird data does not match Cell 8A -- paste output back.")
master = np.random.RandomState(2026).permutation(100)       # same fixed permutation rule as BGL
yv, yt = D['val']['y'], D['test']['y']

def novelty_masks(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    tr_exact = set(ex('train', i) for i in range(len(D['train']['y'])))
    ms = lambda s, i: np.sort(D[s]['X'][i, :D[s]['L'][i]]).tobytes()      # multiset key (same as count vector)
    tr_multi = set(ms('train', i) for i in range(len(D['train']['y'])))
    n = len(D['test']['y'])
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([ex('test', i) not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([ms('test', i) not in tr_multi for i in range(n)])}
masks = novelty_masks(D)
print(f"  test exact-novel {masks['exact_novel'].sum():,} (anomalous {yt[masks['exact_novel']].sum():,}) | "
      f"multiset-novel {masks['multiset_novel'].sum():,} (anomalous {yt[masks['multiset_novel']].sum():,})")

def transform(X, L, cond, master, rng):
    if cond == 'semantic':
        return X
    Y = np.zeros_like(X)
    for i in range(len(L)):
        l = int(L[i])
        order = master[master < l] if cond == 'shuffled_fixed' else rng.permutation(l)
        Y[i, :l] = X[i, :l][order]
    return Y

def apply_condition(cond):
    rng = np.random.RandomState(PER_SESSION_SEED)
    return {s: transform(D[s]['X'], D[s]['L'], cond, master, rng) for s in ['train', 'val', 'test']}

def lm_arrays(X, L, V):
    pos = np.arange(X.shape[1])[None, :]
    valid = pos < L[:, None]
    inp = np.zeros_like(X); inp[:, 0] = V + 1; inp[:, 1:] = X[:, :-1]
    return np.where(valid, inp, 0), np.where(valid, X - 1, -100)

def tune_threshold(score, y):
    order = np.argsort(-score, kind='mergesort'); s = score[order]; yy = y[order]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp, fp = tp[last], fp[last]
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(int(yy.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return float(s[last[i]]), float(f1[i])

def tune_K(vs, yv, V):
    cA = np.bincount(vs[yv == 1], minlength=V + 2); cN = np.bincount(vs[yv == 0], minlength=V + 2)
    tA = np.cumsum(cA[::-1])[::-1]; tN = np.cumsum(cN[::-1])[::-1]
    Ks = np.arange(1, V + 1); tp, fp = tA[Ks + 1], tN[Ks + 1]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0); rec = tp / max(int(yv.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return int(Ks[i]), float(f1[i])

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

def keep_done(path, key_cols, done_keys):
    if os.path.exists(path):
        e = pd.read_csv(path)
        e[e[key_cols].apply(tuple, axis=1).isin(done_keys)].to_csv(path, index=False)

# ================================================================================
# STAGE 1 — order-free baselines (Cell 2 settings)
# ================================================================================
t_all = time.time()
bdone = set()
if os.path.exists(BASE_CSV):
    b = pd.read_csv(BASE_CSV); bdone = set(map(tuple, b[['arm', 'seed']].drop_duplicates().values))

def brecord(arm, seed, pred, score, **extra):
    np.savez_compressed(os.path.join(BASE_PRED, f'TB_{arm}_seed{seed}.npz'),
                        y=yt.astype(np.int8), pred=pred.astype(np.int8), score=score.astype(np.float32))
    rows = []
    for sub, m in masks.items():
        r = {c: np.nan for c in BCOLS}
        r.update(dict(dataset='TB', arm=arm, seed=seed, subset=sub, **metrics(yt, pred, score, m), **extra))
        rows.append(r)
    append_csv(BASE_CSV, rows, BCOLS)
    f = rows[0]
    print(f"  TB {arm:28s} seed {seed:>4}: F1={f['f1']:.4f} P={f['precision']:.4f} R={f['recall']:.4f} "
          f"FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} | exact-novel F1={rows[1]['f1']:.4f}  ({extra.get('secs', 0):.0f}s)")

print("\n" + "=" * 120); print("STAGE 1 — order-free baselines on count vectors"); print("=" * 120)
Xtr, ytr, Xva, Xte = D['train']['freq'], D['train']['y'], D['val']['freq'], D['test']['freq']
Xn = Xtr[ytr == 0]
for seed in SEEDS:
    if ('random_forest', seed) in bdone: continue
    t1 = time.time()
    m = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced', random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    brecord('random_forest', seed, m.predict(Xte), m.predict_proba(Xte)[:, 1], secs=time.time() - t1)
if ('logistic_regression', 42) not in bdone:
    t1 = time.time()
    m = LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42).fit(Xtr, ytr)
    brecord('logistic_regression', 42, m.predict(Xte), m.predict_proba(Xte)[:, 1], secs=time.time() - t1)
if ('logistic_regression_scaled', 42) not in bdone:
    t1 = time.time()
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)).fit(Xtr, ytr)
    brecord('logistic_regression_scaled', 42, m.predict(Xte), m.predict_proba(Xte)[:, 1], secs=time.time() - t1)
for seed in SEEDS:
    if ('isolation_forest', seed) in bdone: continue
    t1 = time.time()
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xn)
    vs, ts = -m.score_samples(Xva), -m.score_samples(Xte)
    thr, vf1 = tune_threshold(vs, yv)
    brecord('isolation_forest', seed, (ts >= thr).astype(int), ts, secs=time.time() - t1, val_f1=vf1, threshold=thr)
if ('pca_residual', 0) not in bdone:
    t1 = time.time()
    mu = Xn.mean(0)
    pca = PCA(n_components=0.95, svd_solver='full').fit(Xn - mu)
    spe = lambda X: (((X - mu) - pca.inverse_transform(pca.transform(X - mu))) ** 2).sum(1)
    vs, ts = spe(Xva), spe(Xte)
    thr, vf1 = tune_threshold(vs, yv)
    brecord('pca_residual', 0, (ts >= thr).astype(int), ts, secs=time.time() - t1, val_f1=vf1, threshold=thr,
            n_components=int(pca.n_components_))
del Xn
print(f"  Stage 1 finished at {(time.time() - t_all) / 60:.1f} min")

# ================================================================================
# models
# ================================================================================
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

def build(arch):
    if arch == 'lstm': return DeepLogLSTM(V, V).to(dev)
    if arch == 'attn': return CausalSelfAttentionLogModel(V + 2, 16, 64, V, 100).to(dev)
    if arch == 'sup_bilstm': return SupBiLSTM(V).to(dev)
    return SupTransformer(V).to(dev)

@torch.no_grad()
def lm_scores(model, inp, tgt, bs=512):
    """Max-rank score, mean per-event NLL and summed NLL (for validation loss) per sequence."""
    model.eval()
    mr = np.zeros(len(inp), dtype=np.int32); nll = np.zeros(len(inp)); lsum, cnt = 0.0, 0
    for b in range(0, len(inp), bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1
        mr[b:b+bs] = torch.where(valid, rank, torch.zeros_like(rank)).max(1).values.cpu().numpy()
        ce = nn.functional.cross_entropy(lg.transpose(1, 2), t.clamp(min=0), reduction='none') * valid
        nll[b:b+bs] = (ce.sum(1) / valid.sum(1)).cpu().numpy(); lsum += ce.sum().item(); cnt += int(valid.sum())
    return mr, nll, lsum / cnt

@torch.no_grad()
def sup_scores(model, X, L, bs=1024):
    model.eval()
    out = np.zeros(len(X))
    for b in range(0, len(X), bs):
        out[b:b+bs] = model(torch.from_numpy(X[b:b+bs]).to(dev), torch.from_numpy(L[b:b+bs]).to(dev)).float().cpu().numpy()
    return out

# ================================================================================
# STAGES 2-3 — next-event and supervised sequence models
# ================================================================================
done = set()
if os.path.exists(NN_CSV):
    prev = pd.read_csv(NN_CSV)
    last = prev.apply(lambda r: r['epoch'] == (max(LM_EPOCHS) if r['arch'] in ('lstm', 'attn') else max(SUP_EPOCHS)), axis=1)
    done = set(map(tuple, prev.loc[last, KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(NN_CSV, index=False)
keep_done(EP_CSV, KEY, done)
print("\n" + "=" * 120); print(f"STAGES 2-3 — sequence models | runs already complete: {len(done)}"); print("=" * 120)

def run_one(arch, cond, seed, C):
    lmode = arch in ('lstm', 'attn')
    epochs = LM_EPOCHS if lmode else SUP_EPOCHS
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(arch); opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(seed); t0 = time.time()
    if lmode:
        nm = D['train']['y'] == 0
        tr_in, tr_tg = lm_arrays(C['train'][nm], D['train']['L'][nm], V)
        A = torch.from_numpy(tr_in).to(dev); B = torch.from_numpy(tr_tg).to(dev)
        va = lm_arrays(C['val'], D['val']['L'], V); te = lm_arrays(C['test'], D['test']['L'], V)
        crit = nn.CrossEntropyLoss(ignore_index=-100)
    else:
        A = torch.from_numpy(C['train']).to(dev); Lt = torch.from_numpy(D['train']['L']).to(dev)
        B = torch.from_numpy(D['train']['y'].astype(np.float32)).to(dev)
        pw = torch.tensor((D['train']['y'] == 0).sum() / max(D['train']['y'].sum(), 1), dtype=torch.float32, device=dev)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    n = A.shape[0]
    for ep in range(1, max(epochs) + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(A[idx]).reshape(-1, V), B[idx].reshape(-1)) if lmode else crit(model(A[idx], Lt[idx]), B[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        vloss = np.nan
        if ep in epochs:
            if lmode:
                vs, _, vloss = lm_scores(model, *va); ts, _, _ = lm_scores(model, *te)
                K, vf1 = tune_K(vs, yv, V); pred = (ts > K).astype(int); thr = np.nan; tsf = ts.astype(float)
            else:
                vs = sup_scores(model, C['val'], D['val']['L']); tsf = sup_scores(model, C['test'], D['test']['L'])
                thr, vf1 = tune_threshold(vs, yv); pred = (tsf >= thr).astype(int); K = np.nan
            rows = []
            for sub, m in masks.items():
                r = {c: np.nan for c in NCOLS}
                r.update(dict(dataset='TB', arch=arch, condition=cond, seed=seed, epoch=ep, subset=sub,
                              **metrics(yt, pred, tsf, m), K=K, thr=thr, val_f1=vf1, val_loss=vloss,
                              train_loss=tot / nb, secs=time.time() - t0))
                rows.append(r)
            tag = f'TB_{arch}_{cond}_seed{seed}_ep{ep}'
            np.savez_compressed(os.path.join(PRED_DIR, tag + '.npz'), val_scores=np.asarray(vs, np.float32),
                                test_scores=np.asarray(tsf, np.float32), K=K, thr=thr)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, tag + '.pt'))
            append_csv(NN_CSV, rows, NCOLS)
            f, nv = rows[0], rows[1]
            print(f"  TB {arch:10s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} P={f['precision']:.4f} "
                  f"R={f['recall']:.4f} FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} "
                  f"{'K=' + str(K) if lmode else 'thr=%.3f' % thr} | exact-novel F1={nv['f1']:.4f}  ({time.time()-t0:.0f}s)")
        append_csv(EP_CSV, [dict(dataset='TB', arch=arch, condition=cond, seed=seed, epoch=ep,
                                 train_loss=tot / nb, val_loss=vloss)], ['dataset', 'arch', 'condition', 'seed',
                                                                        'epoch', 'train_loss', 'val_loss'])
    del model, opt, A, B; torch.cuda.empty_cache()

QUEUE = [(a, c) for a in ['lstm', 'sup_bilstm', 'attn', 'sup_trans'] for c in CONDITIONS]
for arch, cond in QUEUE:
    todo = [s for s in SEEDS if ('TB', arch, cond, s) not in done]
    if not todo: continue
    C = apply_condition(cond)
    print(f"-- TB {arch} {cond}: seeds to run={len(todo)}")
    for seed in todo:
        run_one(arch, cond, seed, C); done.add(('TB', arch, cond, seed))
    del C
print(f"  Stages 2-3 finished at {(time.time() - t_all) / 60:.1f} min")

# ================================================================================
# STAGE 4 — positive control on Thunderbird (order-only copies of normal test windows)
# ================================================================================
def make_pairs(n_src, seed):                       # identical rule to Cells 6-7
    rng = np.random.RandomState(seed)
    seen = {D['train']['X'][i, :D['train']['L'][i]].tobytes() for i in np.where(D['train']['y'] == 0)[0]}
    Xt, Lt_, yt_ = D['test']['X'], D['test']['L'], D['test']['y']
    cand = [i for i in np.where(yt_ == 0)[0] if len(np.unique(Xt[i, :Lt_[i]])) >= 2]
    rng.shuffle(cand)
    pairs = {p: [] for p in PTYPES}
    for i in cand:
        if all(len(pairs[p]) >= n_src for p in PTYPES): break
        s = Xt[i, :Lt_[i]]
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
        S = Xt[idx].copy(); L = Lt_[idx].copy(); M = np.zeros_like(S)
        for k, (_, c) in enumerate(pairs[p]): M[k, :len(c)] = c
        out[p] = (S, M, L)
    return out

print("\n" + "=" * 120); print("STAGE 4 — order-only copies of normal test windows"); print("=" * 120)
pairs = make_pairs(2000, seed=31)
for p in PTYPES:
    S, M, L = pairs[p]
    same = all(np.array_equal(np.sort(S[k, :L[k]]), np.sort(M[k, :L[k]])) and not np.array_equal(S[k], M[k]) for k in range(len(L)))
    print(f"  {p:15s}: pairs={len(L):,} | same multiset, different order: {'PASS' if same else 'FAIL'}")
    if not same: raise SystemExit("STOP: perturbation gate failed -- paste output back.")
rows = []
for arch in ['lstm', 'attn', 'sup_bilstm', 'sup_trans']:
    final_ep = max(LM_EPOCHS) if arch in ('lstm', 'attn') else max(SUP_EPOCHS)
    for cond in CONDITIONS:
        rS, rM = np.random.RandomState(4001), np.random.RandomState(4002)
        arr = {p: (transform(pairs[p][0], pairs[p][2], cond, master, rS), transform(pairs[p][1], pairs[p][2], cond, master, rM),
                   pairs[p][2]) for p in PTYPES}
        for seed in SEEDS:
            tag = f'TB_{arch}_{cond}_seed{seed}_ep{final_ep}'
            if not os.path.exists(os.path.join(CKPT_DIR, tag + '.pt')): print("  MISSING", tag); continue
            model = build(arch); model.load_state_dict(torch.load(os.path.join(CKPT_DIR, tag + '.pt'), map_location=dev))
            z = np.load(os.path.join(PRED_DIR, tag + '.npz'))
            for p in PTYPES:
                St, Mt, L = arr[p]
                if arch in ('lstm', 'attn'):
                    smr, snl, _ = lm_scores(model, *lm_arrays(St, L, V)); mmr, mnl, _ = lm_scores(model, *lm_arrays(Mt, L, V))
                    K = int(z['K']); det, fps = float((mmr > K).mean()), float((smr > K).mean())
                    a1 = roc_auc_score(np.r_[np.zeros(len(smr)), np.ones(len(mmr))], np.r_[smr, mmr])
                    a2 = roc_auc_score(np.r_[np.zeros(len(snl)), np.ones(len(mnl))], np.r_[snl, mnl])
                else:
                    ss, ms = sup_scores(model, St, L), sup_scores(model, Mt, L)
                    thr = float(z['thr']); det, fps = float((ms >= thr).mean()), float((ss >= thr).mean())
                    a1 = roc_auc_score(np.r_[np.zeros(len(ss)), np.ones(len(ms))], np.r_[ss, ms]); a2 = np.nan
                rows.append(dict(dataset='TB', arch=arch, condition=cond, seed=seed, ptype=p, pair_auroc=a1,
                                 pair_auroc_nll=a2, detect_rate=det, fpr_source=fps))
            del model; torch.cuda.empty_cache()
pc = pd.DataFrame(rows); pc.to_csv(PC_CSV, index=False)

# ================================================================================
# SUMMARY
# ================================================================================
b = pd.read_csv(BASE_CSV)
print("\n" + "=" * 120); print("SUMMARY — Thunderbird"); print("=" * 120)
print(b[b.subset.isin(['full', 'exact_novel'])].groupby(['arm', 'subset']).agg(
    runs=('seed', 'nunique'), n_anom=('n_anom', 'first'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
    fpr=('fpr', 'mean'), auroc=('auroc', 'mean'), auprc=('auprc', 'mean')).reset_index().round(4).to_string(index=False))
r = pd.read_csv(NN_CSV)
summ = (r[r.subset.isin(['full', 'exact_novel'])].groupby(['arch', 'condition', 'epoch', 'subset'])
        .agg(runs=('seed', 'nunique'), n_anom=('n_anom', 'first'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
             precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean'),
             auroc=('auroc', 'mean'), auprc=('auprc', 'mean')).reset_index())
summ.to_csv(os.path.join(REV_DIR, 'R2_08_tb_summary.csv'), index=False)
print(summ.round(4).to_string(index=False))
print("\nPositive control (pair AUROC 0.5 = order not used):")
print(pc.groupby(['arch', 'condition', 'ptype']).agg(models=('seed', 'nunique'), pair_auroc=('pair_auroc', 'mean'),
      pair_auroc_nll=('pair_auroc_nll', 'mean'), detect_rate=('detect_rate', 'mean'),
      fpr_source=('fpr_source', 'mean')).reset_index().round(4).to_string(index=False))
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
