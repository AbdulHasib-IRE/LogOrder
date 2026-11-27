# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 9 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 3 — LSTM arm (paper architecture/protocol), FULL LOGGING, HDFS + BGL.
#   Conditions: semantic | shuffled_fixed (paper permutation) | shuffled_session (NEW:
#               independent random order per session -> order genuinely destroyed)
#   15 seeds each; 20 epochs, evaluated at epoch 5 AND epoch 20.
#   Saves per-session val/test max-rank scores, K, val loss, per-epoch train loss,
#   FPR, AUROC/AUPRC, novel-subset metrics, and weights. Restart-safe (half-finished
#   seeds are cleaned up and re-run).
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

assert torch.cuda.is_available(), "No GPU -- connect an L4 runtime before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds'); os.makedirs(PRED_DIR, exist_ok=True)
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt'); os.makedirs(CKPT_DIR, exist_ok=True)
RES_CSV = os.path.join(REV_DIR, 'R2_03_lstm_results.csv')
EP_CSV = os.path.join(REV_DIR, 'R2_03_lstm_epoch_log.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
EVAL_EPOCHS, MAX_EPOCHS, BATCH, LR = (5, 20), 20, 512, 1e-3
PER_SESSION_SEED = 2027
COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'K', 'val_f1', 'val_loss', 'train_loss', 'secs']
EP_COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'train_loss', 'val_loss']
KEY = ['dataset', 'arch', 'condition', 'seed']

# ---------------------------- data ----------------------------
def load_hdfs():
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
        pk = pickle.load(f)
    D = {}
    for s in ['train', 'val', 'test']:
        r = pk['representations'][s]
        D[s] = dict(X=r['ordered'].astype(np.int64), L=r['seq_lengths'].astype(np.int64),
                    y=np.asarray(r['labels']).astype(int), freq=r['freq'].astype(np.float32),
                    saved_shuffled=r['shuffled'])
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

def apply_condition(D, cond, master):
    rng = np.random.RandomState(PER_SESSION_SEED)
    out = {}
    for s in ['train', 'val', 'test']:            # fixed order -> reproducible per-session draws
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

def novelty_masks(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    tr_exact = set(ex('train', i) for i in range(len(D['train']['y'])))
    tr_multi = set(x.tobytes() for x in D['train']['freq'])
    n = len(D['test']['y'])
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([ex('test', i) not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in D['test']['freq']])}

# ---------------------------- model + scoring ----------------------------
class DeepLogLSTM(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, V)
    def forward(self, x):
        o, _ = self.lstm(self.emb(x)); return self.fc(o)

@torch.no_grad()
def score_and_loss(model, inp, tgt, bs=2048):
    model.eval()
    n = len(inp); scores = np.zeros(n, dtype=np.int32); lsum, cnt = 0.0, 0
    for b in range(0, n, bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1                   # rank of true next event (1 = top)
        rank = torch.where(valid, rank, torch.zeros_like(rank))
        scores[b:b+bs] = rank.max(1).values.cpu().numpy()      # session score = max rank (paper Eq. 1)
        lsum += nn.functional.cross_entropy(lg[valid], t[valid], reduction='sum').item(); cnt += int(valid.sum())
    return scores, lsum / cnt

def tune_K(vs, yv, V):
    """Exact replica of the paper: K in 1..V, anomalous if score > K, first K with max val F1."""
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

# ---------------------------- gates (paper 15-seed range +/- 0.05; L4 != T4) ----------------------------
GATES = {('HDFS', 'semantic', 5): (0.44, 0.80), ('HDFS', 'shuffled_fixed', 5): (0.77, 0.94),
         ('BGL', 'semantic', 20): (0.56, 0.90)}

# ---------------------------- restart safety: keep only fully finished seeds ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    done = set(map(tuple, prev.loc[prev['epoch'] == max(EVAL_EPOCHS), KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)        # drop half-finished runs
if os.path.exists(EP_CSV):
    e = pd.read_csv(EP_CSV)
    e[e[KEY].apply(tuple, axis=1).isin(done)].to_csv(EP_CSV, index=False)               # drop half-finished runs
print(f"Runs already complete: {len(done)}")

def run_one(dataset, cond, seed, V, Xin, Xtg, va, te, yv, yt, masks):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DeepLogLSTM(V).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    g = torch.Generator().manual_seed(seed)
    n = Xin.shape[0]; t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); perm = torch.randperm(n, generator=g); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xin[idx]).reshape(-1, V), Xtg[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        ep_row = dict(dataset=dataset, arch='lstm', condition=cond, seed=seed, epoch=ep, train_loss=tot / nb, val_loss=np.nan)
        if ep in EVAL_EPOCHS:
            vs, vloss = score_and_loss(model, *va); ts, _ = score_and_loss(model, *te)
            K, vf1 = tune_K(vs, yv, V); pred = (ts > K).astype(int)
            ep_row['val_loss'] = vloss
            rows = []
            for sub, m in masks.items():
                r = {c: np.nan for c in COLS}
                r.update(dict(dataset=dataset, arch='lstm', condition=cond, seed=seed, epoch=ep, subset=sub,
                              **metrics(yt, pred, ts.astype(float), m), K=K, val_f1=vf1, val_loss=vloss,
                              train_loss=tot / nb, secs=time.time() - t0))
                rows.append(r)
            append_csv(RES_CSV, rows, COLS)
            np.savez_compressed(os.path.join(PRED_DIR, f'{dataset}_lstm_{cond}_seed{seed}_ep{ep}.npz'),
                                val_scores=vs.astype(np.int16), test_scores=ts.astype(np.int16), K=K)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'{dataset}_lstm_{cond}_seed{seed}_ep{ep}.pt'))
            f = rows[0]
            print(f"  {dataset:4s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} P={f['precision']:.4f} "
                  f"R={f['recall']:.4f} FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} K={K} val_loss={vloss:.4f} | "
                  f"exact-novel F1={rows[1]['f1']:.4f}  ({time.time()-t0:.0f}s)")
            gate = GATES.get((dataset, cond, ep))
            if seed == 42 and gate:
                ok = gate[0] <= f['f1'] <= gate[1]
                if dataset == 'HDFS' and cond == 'semantic':
                    ok = ok and 0.195 <= vloss <= 0.220
                print(f"    GATE {dataset} {cond} seed 42 ep{ep}: F1 in [{gate[0]}, {gate[1]}]"
                      f"{' and val_loss in [0.195, 0.220]' if dataset == 'HDFS' and cond == 'semantic' else ''}: "
                      f"{'PASS' if ok else 'FAIL'}")
                if not ok: raise SystemExit("STOP: gate failed -- paste output back.")
        append_csv(EP_CSV, [ep_row], EP_COLS)
    del model, opt; torch.cuda.empty_cache()

# ---------------------------- main loop ----------------------------
for dataset, loader in [('HDFS', load_hdfs), ('BGL', load_bgl)]:
    t0 = time.time()
    V, master, D = loader(); masks = novelty_masks(D)
    print("=" * 120)
    print(f"{dataset}: V={V}, loaded in {time.time()-t0:.0f}s | test {len(D['test']['y']):,} "
          f"(anomalous {D['test']['y'].sum():,}), exact-novel {masks['exact_novel'].sum():,} "
          f"(anomalous {D['test']['y'][masks['exact_novel']].sum():,})")
    if dataset == 'HDFS':
        fx = apply_condition(D, 'shuffled_fixed', master)
        same = all(np.array_equal(fx[s], D[s]['saved_shuffled']) for s in ['train', 'val', 'test'])
        print(f"  GATE paper permutation rebuilt == saved 'shuffled' arrays (all splits): {'PASS' if same else 'FAIL'}")
        if not same: raise SystemExit("STOP: permutation mismatch -- paste output back.")
        del fx
    print("=" * 120)
    for cond in CONDITIONS:
        todo = [s for s in SEEDS if (dataset, 'lstm', cond, s) not in done]
        if not todo: continue
        C = apply_condition(D, cond, master)
        nm = D['train']['y'] == 0
        tr_in, tr_tg = lm_arrays(C['train'][nm], D['train']['L'][nm], V)
        va = lm_arrays(C['val'], D['val']['L'], V); te = lm_arrays(C['test'], D['test']['L'], V)
        Xin, Xtg = torch.from_numpy(tr_in).to(dev), torch.from_numpy(tr_tg).to(dev)
        print(f"-- {dataset} {cond}: train(normal-only)={tr_in.shape}, seeds to run={len(todo)}")
        for seed in todo:
            run_one(dataset, cond, seed, V, Xin, Xtg, va, te, D['val']['y'], D['test']['y'], masks)
        del Xin, Xtg, C, tr_in, tr_tg; torch.cuda.empty_cache()
    del D

# ---------------------------- summary ----------------------------
res = pd.read_csv(RES_CSV)
summ = (res.groupby(['dataset', 'condition', 'epoch', 'subset'])
           .agg(runs=('seed', 'nunique'), n_anom=('n_anom', 'first'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
                precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean'),
                auroc=('auroc', 'mean'), auprc=('auprc', 'mean'), val_loss=('val_loss', 'mean'))
           .reset_index())
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
print("\n" + "=" * 120); print("SUMMARY — LSTM arm (mean over seeds)"); print("=" * 120)
print(summ.round(4).to_string(index=False))
summ.to_csv(os.path.join(REV_DIR, 'R2_03_lstm_summary.csv'), index=False)
