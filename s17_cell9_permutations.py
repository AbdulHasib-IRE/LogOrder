# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 17 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 9 (T4 version) — Is the HDFS fixed-permutation result specific to one permutation? (T4 GPU)
#   The submitted paper used ONE fixed permutation. Here the shuffled_fixed condition is repeated
#   with 5 further fixed permutations, for the LSTM without and with the end-of-session token:
#     P100_paper : RandomState(2026).permutation(100)  (the one the paper's HDFS attention arm used)
#     P300_s11, P300_s22, P300_s33, P300_s44 : RandomState(k).permutation(300), restricted to < L
#   P300_main_T4 : RandomState(2026).permutation(300) = the main permutation of Cells 3-4, RE-RUN HERE on
#                  this GPU, so every permutation is compared with the main one on the same hardware.
#   (The Cell 3-4 runs on the L4 are also shown in the summary, labelled P300_main_L4, for reference.)
#   5 seeds (42, 123, 2026, 5, 7), epochs 5 and 20, everything else identical to Cells 3-4.
#   Recall is split into early-stop (prefix) anomalies and the rest, as in Cell 4.
#   Restart-safe.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, pickle, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

assert torch.cuda.is_available(), "No GPU -- connect a GPU runtime (T4) before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
RES_CSV = os.path.join(REV_DIR, 'R2_09_perm_results.csv')
SEEDS = [42, 123, 2026, 5, 7]
EVAL_EPOCHS, MAX_EPOCHS, BATCH, LR = (5, 20), 20, 512, 1e-3
PERMS = {'P300_main_T4': np.random.RandomState(2026).permutation(300),
         'P100_paper': np.random.RandomState(2026).permutation(100),
         'P300_s11': np.random.RandomState(11).permutation(300), 'P300_s22': np.random.RandomState(22).permutation(300),
         'P300_s33': np.random.RandomState(33).permutation(300), 'P300_s44': np.random.RandomState(44).permutation(300)}
COLS = ['arch', 'perm', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1', 'fpr', 'fp',
        'auroc', 'auprc', 'K', 'val_f1', 'val_loss', 'train_loss', 'secs']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data and helpers (identical to Cells 3-4) ----------------------------
with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
    pk = pickle.load(f)
D = {}
for s in ['train', 'val', 'test']:
    r = pk['representations'][s]
    D[s] = dict(X=r['ordered'].astype(np.int64), L=r['seq_lengths'].astype(np.int64),
                y=np.asarray(r['labels']).astype(int), freq=r['freq'].astype(np.float32))
V = 45; MAIN = np.asarray(pk['master_permutation'])
assert np.array_equal(MAIN, np.random.RandomState(2026).permutation(300)), "main permutation is not RandomState(2026).permutation(300)"
assert np.array_equal(PERMS['P300_main_T4'], MAIN)
for k, P in PERMS.items():
    if k == 'P300_main_T4': continue
    assert not np.array_equal(P[P < 100], MAIN[MAIN < 100]), f"{k} equals the main permutation"
yv, yt = D['val']['y'], D['test']['y']
seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]

def novelty_masks():
    tr_exact = set(seq('train', i).tobytes() for i in range(len(D['train']['y'])))
    tr_multi = set(x.tobytes() for x in D['train']['freq'])
    n = len(yt)
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([seq('test', i).tobytes() not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in D['test']['freq']])}
masks = novelty_masks()
uniq = {seq('train', i).tobytes() for i in np.where(D['train']['y'] == 0)[0]}
pre = set()
for b in uniq:
    a = np.frombuffer(b, dtype=np.int64)
    for k in range(1, len(a)): pre.add(a[:k].tobytes())
an, nm = yt == 1, yt == 0
tpref = np.array([seq('test', i).tobytes() in pre for i in range(len(yt))])
masks.update({'prefix_anoms': nm | (an & tpref), 'other_anoms': nm | (an & ~tpref)})
print(f"HDFS loaded | test anomalies {an.sum():,} (early-stop/prefix {int((an & tpref).sum()):,}) | permutations: {list(PERMS)}")

def fixed_perm(X, L, P):
    Y = np.zeros_like(X)
    for i in range(len(L)):
        l = int(L[i]); Y[i, :l] = X[i, :l][P[P < l]]
    return Y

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

class DeepLogLSTM(nn.Module):
    def __init__(self, V, n_out):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, n_out)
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
        scores[b:b+bs] = torch.where(valid, rank, torch.zeros_like(rank)).max(1).values.cpu().numpy()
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

# ---------------------------- runs ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    done = set(map(tuple, prev.loc[prev.epoch == max(EVAL_EPOCHS), ['arch', 'perm', 'seed']].values))
    prev[prev[['arch', 'perm', 'seed']].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)
print(f"runs already complete: {len(done)} of {2 * len(PERMS) * len(SEEDS)}")
gpu_log = os.path.join(REV_DIR, 'R2_09_gpu.json')
g = json.load(open(gpu_log)) if os.path.exists(gpu_log) else []
g.append(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), gpu=torch.cuda.get_device_name(0), torch=torch.__version__))
json.dump(g, open(gpu_log, 'w'), indent=1)
t_all = time.time()
nmask = D['train']['y'] == 0
for arch in ['lstm', 'lstm_eos']:
    eos = arch == 'lstm_eos'; build = lm_arrays_eos if eos else lm_arrays; n_out = V + 1 if eos else V
    for pname, P in PERMS.items():
        todo = [s for s in SEEDS if (arch, pname, s) not in done]
        if not todo: continue
        C = {s: fixed_perm(D[s]['X'], D[s]['L'], P) for s in ['train', 'val', 'test']}
        tr_in, tr_tg = build(C['train'][nmask], D['train']['L'][nmask], V)
        va = build(C['val'], D['val']['L'], V); te = build(C['test'], D['test']['L'], V)
        Xin, Xtg = torch.from_numpy(tr_in).to(dev), torch.from_numpy(tr_tg).to(dev)
        print(f"-- HDFS {arch} shuffled_fixed with {pname}: seeds to run={len(todo)}")
        for seed in todo:
            torch.manual_seed(seed); np.random.seed(seed)
            model = DeepLogLSTM(V, n_out).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.CrossEntropyLoss(ignore_index=-100)
            gen = torch.Generator().manual_seed(seed); n = Xin.shape[0]; t0 = time.time()
            for ep in range(1, MAX_EPOCHS + 1):
                model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
                for b in range(0, n, BATCH):
                    idx = perm[b:b+BATCH].to(dev)
                    loss = crit(model(Xin[idx]).reshape(-1, n_out), Xtg[idx].reshape(-1))
                    opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
                if ep in EVAL_EPOCHS:
                    vs, vloss = score_and_loss(model, *va); ts, _ = score_and_loss(model, *te)
                    K, vf1 = tune_K(vs, yv, n_out); pred = (ts > K).astype(int)
                    rows = []
                    for sub, m in masks.items():
                        r = {c: np.nan for c in COLS}
                        r.update(dict(arch=arch, perm=pname, seed=seed, epoch=ep, subset=sub,
                                      **metrics(yt, pred, ts.astype(float), m), K=K, val_f1=vf1, val_loss=vloss,
                                      train_loss=tot / nb, secs=time.time() - t0))
                        rows.append(r)
                    np.savez_compressed(os.path.join(PRED_DIR, f'HDFS_{arch}_fixed{pname}_seed{seed}_ep{ep}.npz'),
                                        val_scores=vs.astype(np.int16), test_scores=ts.astype(np.int16), K=K)
                    pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
                    f = rows[0]
                    print(f"  {arch:8s} {pname:12s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} R={f['recall']:.4f} "
                          f"FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} K={K} | recall prefix/other="
                          f"{rows[3]['recall']:.3f}/{rows[4]['recall']:.3f} | exact-novel F1={rows[1]['f1']:.4f}  ({time.time()-t0:.0f}s)")
            del model, opt; torch.cuda.empty_cache()
        del Xin, Xtg, C; torch.cuda.empty_cache()

# ---------------------------- summary, with the Cell 3-4 (L4) runs for the same seeds as reference ----------------------------
res = pd.read_csv(RES_CSV)
main = []                                                       # same 5 seeds from Cells 3-4, re-scored from saved scores
for arch in ['lstm', 'lstm_eos']:
    for cond, label in [('semantic', '(semantic)'), ('shuffled_fixed', 'P300_main_L4'), ('shuffled_session', '(per-session)')]:
        for seed in SEEDS:
            for ep in EVAL_EPOCHS:
                z = np.load(os.path.join(PRED_DIR, f'HDFS_{arch}_{cond}_seed{seed}_ep{ep}.npz'))
                ts = z['test_scores'].astype(int); pred = (ts > int(z['K'])).astype(int)
                for sub, m in masks.items():
                    main.append(dict(arch=arch, perm=label, seed=seed, epoch=ep, subset=sub, **metrics(yt, pred, ts.astype(float), m)))
allr = pd.concat([res, pd.DataFrame(main)], ignore_index=True)
piv = allr[allr.subset.isin(['full', 'prefix_anoms', 'other_anoms', 'exact_novel'])].pivot_table(
    index=['arch', 'epoch', 'perm'], columns='subset', values=['f1', 'recall'], aggfunc='mean')
piv.columns = [f'{a}_{b}' for a, b in piv.columns]
piv = piv[['f1_full', 'recall_prefix_anoms', 'recall_other_anoms', 'f1_exact_novel']]
print("\n" + "=" * 120)
print("SUMMARY — HDFS LSTM, mean over the same 5 seeds (prefix = early-stop anomalies; *_L4 / (semantic) / (per-session) = Cells 3-4 on the L4)")
print("=" * 120)
print(piv.round(4).to_string())
piv.to_csv(os.path.join(REV_DIR, 'R2_09_perm_summary.csv'))
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
