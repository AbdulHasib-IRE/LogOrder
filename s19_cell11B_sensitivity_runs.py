# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 19 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 11B — Sensitivity runs on the Cell 11A data (GPU: T4 or L4).
#   Does the order result change with the parser threshold or the BGL window size?
#   Variants (one setting changed at a time; main study = sim_th 0.4, BGL 100-line windows):
#     BGL  : sim_th 0.3 / 0.5 with 100-line windows; sim_th 0.4 with 20-, 50-, 200-line windows
#     HDFS : sim_th 0.3 / 0.5
#   Models, identical to the main cells:
#     BGL  : next-event LSTM (Cell 3; 20 epochs, eval 5 and 20) + supervised BiLSTM (Cell 7; 10 epochs, eval 5 and 10)
#     HDFS : next-event LSTM with end-of-session token (Cell 4; 20 epochs, eval 5 and 20)
#   Conditions: semantic | shuffled_fixed (RandomState(2026).permutation: 300 for HDFS, W for BGL) |
#               shuffled_session (RandomState(2027), drawn train -> val -> test as in Cells 3-7).
#   5 seeds (42, 123, 2026, 5, 7). The main-study runs for the same seeds are shown beside them.
#   Order: BGL variants first (fast), then HDFS. Restart-safe: finished runs are skipped.
#   Random forest on the same files is done separately on a CPU runtime (Cell 11C).
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

assert torch.cuda.is_available(), "No GPU -- connect a GPU runtime (T4 or L4) before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
SENS_DIR = os.path.join(ROOT, 'For Journal', 'data', 'sensitivity')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
RES_CSV = os.path.join(REV_DIR, 'R2_11_sens_results.csv')
SEEDS = [42, 123, 2026, 5, 7]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
PER_SESSION_SEED, BATCH, LR = 2027, 512, 1e-3
EPOCHS = {'lstm': (20, (5, 20)), 'lstm_eos': (20, (5, 20)), 'sup_bilstm': (10, (5, 10))}
VARIANTS = [('BGL_th0.3_W100', 'BGL', ['lstm', 'sup_bilstm']), ('BGL_th0.5_W100', 'BGL', ['lstm', 'sup_bilstm']),
            ('BGL_th0.4_W20', 'BGL', ['lstm', 'sup_bilstm']), ('BGL_th0.4_W50', 'BGL', ['lstm', 'sup_bilstm']),
            ('BGL_th0.4_W200', 'BGL', ['lstm', 'sup_bilstm']),
            ('HDFS_th0.3', 'HDFS', ['lstm_eos']), ('HDFS_th0.5', 'HDFS', ['lstm_eos'])]
COLS = ['variant', 'dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'thr', 'val_f1', 'val_loss', 'train_loss', 'secs']
KEY = ['variant', 'arch', 'condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data and conditions (same rules as Cells 3-7) ----------------------------
def load_variant(name):
    z = np.load(os.path.join(SENS_DIR, name + '.npz'))
    D = {s: dict(X=z[f'X_{s}'].astype(np.int64), L=z[f'L_{s}'].astype(np.int64), y=z[f'y_{s}'].astype(int))
         for s in ['train', 'val', 'test']}
    return int(z['V']), D

def apply_condition(D, cond, master):
    rng = np.random.RandomState(PER_SESSION_SEED)
    out = {}
    for s in ['train', 'val', 'test']:
        X, L = D[s]['X'], D[s]['L']
        if cond == 'semantic':
            out[s] = X; continue
        Y = np.zeros_like(X)
        for i in range(len(L)):
            l = int(L[i])
            order = master[master < l] if cond == 'shuffled_fixed' else rng.permutation(l)
            Y[i, :l] = X[i, :l][order]
        out[s] = Y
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

def subset_masks(D, ds):
    seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]
    n_tr, n = len(D['train']['y']), len(D['test']['y'])
    tr_exact = {seq('train', i).tobytes() for i in range(n_tr)}
    tr_multi = {np.sort(seq('train', i)).tobytes() for i in range(n_tr)}      # same multiset <=> same sorted sequence
    m = {'full': np.ones(n, bool),
         'exact_novel': np.array([seq('test', i).tobytes() not in tr_exact for i in range(n)]),
         'multiset_novel': np.array([np.sort(seq('test', i)).tobytes() not in tr_multi for i in range(n)])}
    if ds == 'HDFS':                                                             # early-stop (prefix) anomalies, as in Cell 4
        uniq = {seq('train', i).tobytes() for i in np.where(D['train']['y'] == 0)[0]}
        pre = set()
        for b in uniq:
            a = np.frombuffer(b, dtype=np.int64)
            for k in range(1, len(a)): pre.add(a[:k].tobytes())
        yt = D['test']['y']; an, nm = yt == 1, yt == 0
        tp = np.array([seq('test', i).tobytes() in pre for i in range(n)])
        m.update({'prefix_anoms': nm | (an & tp), 'other_anoms': nm | (an & ~tp)})
    return m

# ---------------------------- models and scoring (copied from Cells 3, 4 and 7) ----------------------------
class DeepLogLSTM(nn.Module):
    def __init__(self, V, n_out):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, n_out)
    def forward(self, x):
        o, _ = self.lstm(self.emb(x)); return self.fc(o)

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

@torch.no_grad()
def lm_score_and_loss(model, inp, tgt, bs=2048):
    model.eval()
    n = len(inp); scores = np.zeros(n, dtype=np.int32); lsum, cnt = 0.0, 0
    for b in range(0, n, bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1
        scores[b:b+bs] = torch.where(valid, rank, torch.zeros_like(rank)).max(1).values.cpu().numpy()
        lsum += nn.functional.cross_entropy(lg[valid], t[valid], reduction='sum').item(); cnt += int(valid.sum())
    return scores, lsum / cnt

@torch.no_grad()
def sup_scores(model, X, L, bs=2048):
    model.eval()
    out = np.zeros(len(X), dtype=np.float64)
    for b in range(0, len(X), bs):
        out[b:b+bs] = model(torch.from_numpy(X[b:b+bs]).to(dev), torch.from_numpy(L[b:b+bs]).to(dev)).float().cpu().numpy()
    return out

def tune_K(vs, yv, V):
    cA = np.bincount(vs[yv == 1], minlength=V + 2); cN = np.bincount(vs[yv == 0], minlength=V + 2)
    tA = np.cumsum(cA[::-1])[::-1]; tN = np.cumsum(cN[::-1])[::-1]
    Ks = np.arange(1, V + 1); tp, fp = tA[Ks + 1], tN[Ks + 1]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0); rec = tp / max(int(yv.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return int(Ks[i]), float(f1[i])

def tune_threshold(score, y):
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
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0) if n_anom else (np.nan,) * 4
    both = n_anom > 0 and n_norm > 0
    return dict(n=int(mask.sum()), n_anom=n_anom, precision=p, recall=r, f1=f1,
                fpr=fp / n_norm if n_norm else np.nan, fp=fp,
                auroc=roc_auc_score(y, score) if both else np.nan,
                auprc=average_precision_score(y, score) if both else np.nan)

def write_rows(variant, ds, arch, cond, seed, ep, D, masks, pred, ts, thr, vf1, vloss, tl, t0, vs):
    rows = []
    for sub, m in masks.items():
        r = {c: np.nan for c in COLS}
        r.update(dict(variant=variant, dataset=ds, arch=arch, condition=cond, seed=seed, epoch=ep, subset=sub,
                      **metrics(D['test']['y'], pred, ts.astype(float), m), thr=thr, val_f1=vf1, val_loss=vloss,
                      train_loss=tl, secs=time.time() - t0))
        rows.append(r)
    np.savez_compressed(os.path.join(PRED_DIR, f'SENS_{variant}_{arch}_{cond}_seed{seed}_ep{ep}.npz'),
                        val_scores=vs.astype(np.float32), test_scores=ts.astype(np.float32), thr=thr)
    pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
    f = rows[0]
    print(f"  {variant:15s} {arch:10s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} R={f['recall']:.4f} "
          f"FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} | exact-novel F1={rows[1]['f1']:.4f}  "
          f"({time.time()-t0:.0f}s)")
    return f

def run_lm(variant, ds, arch, cond, seed, V, C, D, masks):
    eos = arch == 'lstm_eos'; build = lm_arrays_eos if eos else lm_arrays; n_out = V + 1 if eos else V
    nm = D['train']['y'] == 0
    tr_in, tr_tg = build(C['train'][nm], D['train']['L'][nm], V)
    va = build(C['val'], D['val']['L'], V); te = build(C['test'], D['test']['L'], V)
    Xin, Xtg = torch.from_numpy(tr_in).to(dev), torch.from_numpy(tr_tg).to(dev)
    torch.manual_seed(seed); np.random.seed(seed)
    model = DeepLogLSTM(V, n_out).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.CrossEntropyLoss(ignore_index=-100)
    gen = torch.Generator().manual_seed(seed); n = Xin.shape[0]; t0 = time.time()
    max_ep, eval_ep = EPOCHS[arch]; f = None
    for ep in range(1, max_ep + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xin[idx]).reshape(-1, n_out), Xtg[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if ep in eval_ep:
            vs, vloss = lm_score_and_loss(model, *va); ts, _ = lm_score_and_loss(model, *te)
            K, vf1 = tune_K(vs, D['val']['y'], n_out); pred = (ts > K).astype(int)
            f = write_rows(variant, ds, arch, cond, seed, ep, D, masks, pred, ts, K, vf1, vloss, tot / nb, t0, vs)
    del model, opt, Xin, Xtg; torch.cuda.empty_cache()
    return f

def run_sup(variant, ds, arch, cond, seed, V, C, D, masks):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SupBiLSTM(V).to(dev)
    ytr = D['train']['y']
    pos_weight = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight); opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xtr = torch.from_numpy(C['train']).to(dev); Ltr = torch.from_numpy(D['train']['L']).to(dev)
    Ytr = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    gen = torch.Generator().manual_seed(seed); n = len(ytr); t0 = time.time()
    max_ep, eval_ep = EPOCHS[arch]; f = None
    for ep in range(1, max_ep + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xtr[idx], Ltr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if ep in eval_ep:
            vs = sup_scores(model, C['val'], D['val']['L']); ts = sup_scores(model, C['test'], D['test']['L'])
            thr, vf1 = tune_threshold(vs, D['val']['y']); pred = (ts >= thr).astype(int)
            f = write_rows(variant, ds, arch, cond, seed, ep, D, masks, pred, ts, thr, vf1, np.nan, tot / nb, t0, vs)
    del model, opt, Xtr, Ltr, Ytr; torch.cuda.empty_cache()
    return f

# ---------------------------- restart safety ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    last_ep = prev['arch'].map({a: e[1][-1] for a, e in EPOCHS.items()})
    done = set(map(tuple, prev.loc[prev['epoch'] == last_ep, KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)       # drop half-finished runs
total = sum(len(a) * len(CONDITIONS) * len(SEEDS) for _, _, a in VARIANTS)
print(f"runs already complete: {len(done)} of {total}")

# ---------------------------- main loop ----------------------------
t_all = time.time()
for variant, ds, archs in VARIANTS:
    todo = [(a, c, s) for a in archs for c in CONDITIONS for s in SEEDS if (variant, a, c, s) not in done]
    if not todo:
        print(f"{variant}: all runs done"); continue
    t0 = time.time(); V, D = load_variant(variant); masks = subset_masks(D, ds)
    W = D['train']['X'].shape[1]
    master = np.random.RandomState(2026).permutation(300 if ds == 'HDFS' else W)
    # gates: shapes, labels, and that each condition keeps every session's multiset of events
    ok = all(D[s]['X'].shape[0] == len(D[s]['y']) == len(D[s]['L']) and D[s]['L'].min() >= 1 and
             D[s]['L'].max() <= W and set(np.unique(D[s]['y'])) <= {0, 1} for s in D)
    print("=" * 120)
    print(f"{variant}: V={V}, window/truncation {W}, train/val/test = "
          f"{[(len(D[s]['y']), int(D[s]['y'].sum())) for s in ['train', 'val', 'test']]} (n, anomalous) | "
          f"exact-novel test {int(masks['exact_novel'].sum()):,} | loaded in {time.time()-t0:.0f}s | GATE shapes: {'PASS' if ok else 'FAIL'}")
    if not ok: raise SystemExit("STOP: data shape gate failed -- paste output back.")
    print("=" * 120)
    for cond in CONDITIONS:
        jobs = [(a, s) for a, c, s in todo if c == cond]
        if not jobs: continue
        C = apply_condition(D, cond, master)
        chk = np.random.RandomState(0).choice(len(D['test']['y']), min(200, len(D['test']['y'])), replace=False)
        same = all(np.array_equal(np.sort(C['test'][i, :D['test']['L'][i]]), np.sort(D['test']['X'][i, :D['test']['L'][i]]))
                   and not C['test'][i, D['test']['L'][i]:].any() for i in chk)
        print(f"-- {variant} {cond}: runs to do {len(jobs)} | GATE same events per session, padding untouched: {'PASS' if same else 'FAIL'}")
        if not same: raise SystemExit("STOP: condition gate failed -- paste output back.")
        for arch, seed in jobs:
            f = (run_sup if arch == 'sup_bilstm' else run_lm)(variant, ds, arch, cond, seed, V, C, D, masks)
            if seed == 42 and cond == 'semantic' and not (f['auroc'] > 0.6):
                raise SystemExit(f"STOP: {variant} {arch} semantic seed 42 has test AUROC {f['auroc']:.3f} -- paste output back.")
        del C; torch.cuda.empty_cache()
    del D

# ---------------------------- summary, with the main-study runs for the same seeds ----------------------------
res = pd.read_csv(RES_CSV)
ref = []
m3 = pd.read_csv(os.path.join(REV_DIR, 'R2_03_lstm_results.csv'))
ref.append(m3[(m3.dataset == 'BGL') & m3.seed.isin(SEEDS)].assign(variant='BGL_th0.4_W100 (main)', arch='lstm'))
m4 = pd.read_csv(os.path.join(REV_DIR, 'R2_04_eos_results.csv'))
ref.append(m4[m4.seed.isin(SEEDS)].assign(variant='HDFS_th0.4 (main)', arch='lstm_eos'))
m7 = pd.read_csv(os.path.join(REV_DIR, 'R2_07_sup_results.csv'))
ref.append(m7[(m7.dataset == 'BGL') & (m7.arch == 'bilstm') & m7.seed.isin(SEEDS)].assign(variant='BGL_th0.4_W100 (main)', arch='sup_bilstm'))
allr = pd.concat([res] + [r[[c for c in res.columns if c in r.columns]] for r in ref], ignore_index=True)
full = allr[allr.subset == 'full']
last = full[full.epoch == full.arch.map({a: e[1][-1] for a, e in EPOCHS.items()})]
piv = last.pivot_table(index=['arch', 'variant'], columns='condition', values=['f1', 'auroc'], aggfunc='mean')
piv.columns = [f'{a}_{b}' for a, b in piv.columns]
cnt = last.groupby(['arch', 'variant']).seed.nunique().rename('seeds')
piv = piv.join(cnt)
print("\n" + "=" * 120)
print("SUMMARY — test F1 / AUROC at the last epoch (20 next-event, 10 supervised), mean over the same 5 seeds")
print("=" * 120)
print(piv.round(4).to_string())
piv.to_csv(os.path.join(REV_DIR, 'R2_11_sens_summary.csv'))
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
