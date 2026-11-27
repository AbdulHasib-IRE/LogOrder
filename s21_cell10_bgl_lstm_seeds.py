# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 21 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 10 — BGL next-event LSTM: 105 extra seeds (120 in total) for the F1 equivalence test (GPU: T4 or L4).
#   Exactly the Cell 3 model, data, conditions and protocol (20 epochs, evaluated at 5 and 20, K tuned on
#   validation F1). Seeds 1001-1105 (none of them among the 15 Cell 3 seeds).
#   Seed-major loop: each seed runs all three conditions before the next seed starts, so any stop leaves a
#   balanced set of complete seeds. Results go to a separate file (Cell 3's file is not touched).
#   Gate first: the saved Cell 3 checkpoint (BGL semantic, seed 42, epoch 20) is re-scored with the arrays
#   built here and must reproduce the saved Cell 3 scores (allowing a few near-tied ranks to move on a GPU
#   other than the L4 that Cell 3 used).
#   Restart-safe: finished (condition, seed) runs are skipped; half-finished ones are removed and re-run.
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
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt')
RES_CSV = os.path.join(REV_DIR, 'R2_10_bgl_lstm_seeds.csv')
OLD_SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
SEEDS = list(range(1001, 1106))
assert len(SEEDS) == 105 and not set(SEEDS) & set(OLD_SEEDS)
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
EVAL_EPOCHS, MAX_EPOCHS, BATCH, LR, PER_SESSION_SEED = (5, 20), 20, 512, 1e-3, 2027
COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'K', 'val_f1', 'val_loss', 'train_loss', 'secs']
KEY = ['condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data, conditions, model (copied from Cell 3) ----------------------------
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

def novelty_masks(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    tr_exact = set(ex('train', i) for i in range(len(D['train']['y'])))
    tr_multi = set(x.tobytes() for x in D['train']['freq'])
    n = len(D['test']['y'])
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([ex('test', i) not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in D['test']['freq']])}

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
        rank = (lg > true_logit).sum(-1) + 1
        rank = torch.where(valid, rank, torch.zeros_like(rank))
        scores[b:b+bs] = rank.max(1).values.cpu().numpy()
        lsum += nn.functional.cross_entropy(lg[valid], t[valid], reduction='sum').item(); cnt += int(valid.sum())
    return scores, lsum / cnt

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
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0) if n_anom else (np.nan,) * 4
    both = n_anom > 0 and n_norm > 0
    return dict(n=int(mask.sum()), n_anom=n_anom, precision=p, recall=r, f1=f1,
                fpr=fp / n_norm if n_norm else np.nan, fp=fp,
                auroc=roc_auc_score(y, score) if both else np.nan,
                auprc=average_precision_score(y, score) if both else np.nan)

# ---------------------------- load, build arrays for all conditions once ----------------------------
t_all = time.time()
V, master, D = load_bgl(); masks = novelty_masks(D)
yv, yt = D['val']['y'], D['test']['y']
nm = D['train']['y'] == 0
ARR = {}
for cond in CONDITIONS:
    C = apply_condition(D, cond, master)
    tr_in, tr_tg = lm_arrays(C['train'][nm], D['train']['L'][nm], V)
    ARR[cond] = dict(Xin=torch.from_numpy(tr_in).to(dev), Xtg=torch.from_numpy(tr_tg).to(dev),
                     va=lm_arrays(C['val'], D['val']['L'], V), te=lm_arrays(C['test'], D['test']['L'], V))
print(f"BGL loaded: V={V}, train normal windows {int(nm.sum()):,}, test {len(yt):,} (anomalous {int(yt.sum()):,}) "
      f"| arrays for 3 conditions built in {time.time()-t_all:.0f}s")

# gate: Cell 3 checkpoint re-scored with these arrays reproduces Cell 3's saved scores
model = DeepLogLSTM(V).to(dev)
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, 'BGL_lstm_semantic_seed42_ep20.pt'), map_location=dev))
rs, _ = score_and_loss(model, *ARR['semantic']['te'])
z = np.load(os.path.join(PRED_DIR, 'BGL_lstm_semantic_seed42_ep20.npz'))
saved, K3 = z['test_scores'].astype(int), int(z['K'])
agree = float((rs == saved).mean()); diff = np.abs(rs - saved)[rs != saved]
f1_saved = metrics(yt, (saved > K3).astype(int), saved.astype(float), masks['full'])
f1_here = metrics(yt, (rs > K3).astype(int), rs.astype(float), masks['full'])
# Cell 3 ran on an L4; this GPU may differ (different kernels, and the L4 supports TF32 arithmetic, a T4 does
# not), so a few near-tied ranks among 527 classes can move. Wrong arrays would change most windows and the
# metrics, not a few ranks. Cell 6 re-scored this checkpoint on the L4 with 100% agreement.
ok = agree >= 0.98 and abs(f1_saved['f1'] - f1_here['f1']) < 0.01 and abs(f1_saved['auroc'] - f1_here['auroc']) < 0.002
print(f"GATE Cell 3 checkpoint re-scored here: identical score for {agree:.4%} of test windows "
      f"({len(diff)} differ, median |rank change| {np.median(diff) if len(diff) else 0:.0f}, max {diff.max() if len(diff) else 0}); "
      f"at Cell 3's K={K3}: F1 {f1_saved['f1']:.4f} saved vs {f1_here['f1']:.4f} here, AUROC {f1_saved['auroc']:.4f} vs "
      f"{f1_here['auroc']:.4f} | GPU compute capability {torch.cuda.get_device_capability(0)}, "
      f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}: {'PASS' if ok else 'FAIL'}")
if not ok: raise SystemExit("STOP: arrays or scoring differ from Cell 3 -- paste output back.")
del model; torch.cuda.empty_cache()

# ---------------------------- restart safety ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    done = set(map(tuple, prev.loc[prev['epoch'] == max(EVAL_EPOCHS), KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)        # drop half-finished runs
print(f"runs already complete: {len(done)} of {len(SEEDS) * len(CONDITIONS)}")

# ---------------------------- runs (seed-major) ----------------------------
t_run = time.time(); n_new = 0
for seed in SEEDS:
    for cond in CONDITIONS:
        if (cond, seed) in done: continue
        A = ARR[cond]
        torch.manual_seed(seed); np.random.seed(seed)
        model = DeepLogLSTM(V).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.CrossEntropyLoss(ignore_index=-100)
        g = torch.Generator().manual_seed(seed); n = A['Xin'].shape[0]; t0 = time.time()
        line = []
        for ep in range(1, MAX_EPOCHS + 1):
            model.train(); perm = torch.randperm(n, generator=g); tot, nb = 0.0, 0
            for b in range(0, n, BATCH):
                idx = perm[b:b+BATCH].to(dev)
                loss = crit(model(A['Xin'][idx]).reshape(-1, V), A['Xtg'][idx].reshape(-1))
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
            if ep in EVAL_EPOCHS:
                vs, vloss = score_and_loss(model, *A['va']); ts, _ = score_and_loss(model, *A['te'])
                K, vf1 = tune_K(vs, yv, V); pred = (ts > K).astype(int)
                rows = []
                for sub, m in masks.items():
                    r = {c: np.nan for c in COLS}
                    r.update(dict(dataset='BGL', arch='lstm', condition=cond, seed=seed, epoch=ep, subset=sub,
                                  **metrics(yt, pred, ts.astype(float), m), K=K, val_f1=vf1, val_loss=vloss,
                                  train_loss=tot / nb, secs=time.time() - t0))
                    rows.append(r)
                np.savez_compressed(os.path.join(PRED_DIR, f'BGL_lstm_{cond}_seed{seed}_ep{ep}.npz'),
                                    val_scores=vs.astype(np.int16), test_scores=ts.astype(np.int16), K=K)
                pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
                line.append(f"ep{ep} F1={rows[0]['f1']:.4f} AUROC={rows[0]['auroc']:.4f} K={K}")
        n_new += 1
        print(f"  seed {seed} {cond:16s}: {' | '.join(line)}  ({time.time()-t0:.0f}s)")
        del model, opt; torch.cuda.empty_cache()
    if n_new and seed % 10 == 0:
        print(f"  ... seed {seed} finished, {n_new} runs this session, {(time.time()-t_run)/60:.1f} min")

# ---------------------------- summary: all 120 seeds (15 from Cell 3 + 105 here) ----------------------------
new = pd.read_csv(RES_CSV)
old = pd.read_csv(os.path.join(REV_DIR, 'R2_03_lstm_results.csv'))
old = old[(old.dataset == 'BGL') & old.seed.isin(OLD_SEEDS)]
allr = pd.concat([old[COLS], new[COLS]], ignore_index=True)
full = allr[allr.subset == 'full']
summ = full.groupby(['epoch', 'condition']).agg(seeds=('seed', 'nunique'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
                                                auroc_mean=('auroc', 'mean'), auroc_sd=('auroc', 'std'),
                                                auprc_mean=('auprc', 'mean')).reset_index()
print("\n" + "=" * 110)
print("SUMMARY — BGL next-event LSTM, all seeds (statistics and equivalence tests follow in Cell 13)")
print("=" * 110)
print(summ.round(4).to_string(index=False))
summ.to_csv(os.path.join(REV_DIR, 'R2_10_bgl_lstm_seeds_summary.csv'), index=False)
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
