# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 10 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 4 (v2) — MECHANISM TEST (run BEFORE the attention arm). v2 fixes the worked-example crash.
#   Part 0: HDFS LSTM semantic seed-42 epoch-5 gate, re-checked from the saved CSV.
#   Part A (CPU, minutes): is the HDFS semantic recall ceiling (~0.65) caused by
#           anomalies that are proper PREFIXES of normal sessions (early termination)?
#           (i) prefix census of test anomalies, (ii) session-length-only detector,
#           (iii) recall on prefix vs other anomalies for every saved Cell-3 run.
#   Part B (GPU): LSTM with an explicit END-OF-SESSION target token (EOS), 3 conditions
#           x 15 seeds on HDFS, eval at epoch 5 and 20, full logging, restart-safe.
#           If semantic+EOS reaches shuffled_fixed's recall, the HDFS "shuffling helps"
#           effect is a termination/length artefact, not an order effect.
#   BGL is not used here: every BGL window has length 100, so length cannot leak.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, pickle
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

assert torch.cuda.is_available(), "No GPU -- connect the L4 runtime before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds'); os.makedirs(PRED_DIR, exist_ok=True)
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt'); os.makedirs(CKPT_DIR, exist_ok=True)
LSTM_CSV = os.path.join(REV_DIR, 'R2_03_lstm_results.csv')
RES_CSV = os.path.join(REV_DIR, 'R2_04_eos_results.csv')
EP_CSV = os.path.join(REV_DIR, 'R2_04_eos_epoch_log.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
EVAL_EPOCHS, MAX_EPOCHS, BATCH, LR = (5, 20), 20, 512, 1e-3
PER_SESSION_SEED = 2027
COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'K', 'val_f1', 'val_loss', 'train_loss', 'secs']
EP_COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'train_loss', 'val_loss']
KEY = ['dataset', 'arch', 'condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- shared helpers (identical to Cell 3) ----------------------------
def load_hdfs():
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
        pk = pickle.load(f)
    D = {}
    for s in ['train', 'val', 'test']:
        r = pk['representations'][s]
        D[s] = dict(X=r['ordered'].astype(np.int64), L=r['seq_lengths'].astype(np.int64),
                    y=np.asarray(r['labels']).astype(int), freq=r['freq'].astype(np.float32))
    return 45, np.asarray(pk['master_permutation']), D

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

def novelty_masks(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    tr_exact = set(ex('train', i) for i in range(len(D['train']['y'])))
    tr_multi = set(x.tobytes() for x in D['train']['freq'])
    n = len(D['test']['y'])
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([ex('test', i) not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in D['test']['freq']])}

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

def tune_threshold(score, y):
    """Exact F1-optimal threshold, rule score >= thr (same rule as Cell 2)."""
    best = (-1.0, None)
    for thr in np.unique(score):
        pred = (score >= thr).astype(int)
        f1 = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)[2]
        if f1 > best[0]: best = (f1, thr)
    return best[1], best[0]

# ================================================================================
# PART 0 — HDFS LSTM semantic seed 42 epoch-5 gate (that run finished before the restart)
# ================================================================================
lstm = pd.read_csv(LSTM_CSV)
g = lstm[(lstm.dataset == 'HDFS') & (lstm.condition == 'semantic') & (lstm.seed == 42) &
         (lstm.epoch == 5) & (lstm.subset == 'full')]
assert len(g) == 1, f"expected 1 row for HDFS semantic seed 42 ep5, found {len(g)}"
f1_42, vl_42 = float(g.f1.iloc[0]), float(g.val_loss.iloc[0])
ok = 0.44 <= f1_42 <= 0.80 and 0.195 <= vl_42 <= 0.220
print(f"PART 0  GATE HDFS LSTM semantic seed 42 ep5: F1={f1_42:.4f} (in [0.44,0.80]) "
      f"val_loss={vl_42:.4f} (in [0.195,0.220]): {'PASS' if ok else 'FAIL'}")
if not ok: raise SystemExit("STOP: gate failed -- paste output back.")
n_rows = lstm.groupby(['dataset', 'condition', 'epoch', 'subset']).seed.nunique()
print(f"        Cell-3 CSV completeness: every group has 15 seeds: {bool((n_rows == 15).all())}")

# ================================================================================
# PART A — prefix census, length-only detector, recall by anomaly type
# ================================================================================
t0 = time.time()
V, master, D = load_hdfs(); masks = novelty_masks(D)
seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]
print("\n" + "=" * 120); print("PART A — HDFS mechanism census"); print("=" * 120)

tr_norm_idx = np.where(D['train']['y'] == 0)[0]
uniq_norm = {seq('train', i).tobytes() for i in tr_norm_idx}
prefixes = set()
for b in uniq_norm:
    a = np.frombuffer(b, dtype=np.int64)
    for k in range(1, len(a)):
        prefixes.add(a[:k].tobytes())
print(f"  unique normal training sequences: {len(uniq_norm):,} | their distinct proper prefixes: {len(prefixes):,}")

def census(split):
    y = D[split]['y']; n = len(y)
    is_pref = np.array([seq(split, i).tobytes() in prefixes for i in range(n)])
    is_full = np.array([seq(split, i).tobytes() in uniq_norm for i in range(n)])
    return is_pref, is_full

te_pref, te_full = census('test'); va_pref, va_full = census('val')
yt, yv = D['test']['y'], D['val']['y']
an, nm = yt == 1, yt == 0
print(f"  TEST anomalies: {an.sum():,} | proper prefix of a normal training session: {(te_pref & an).sum():,} "
      f"({(te_pref & an).sum() / an.sum():.4f}) | identical to a normal training session: {(te_full & an).sum():,}")
print(f"  TEST normals  : {nm.sum():,} | proper prefix of a normal training session: {(te_pref & nm).sum():,} "
      f"({(te_pref & nm).sum() / nm.sum():.4f})")
print(f"  VAL  anomalies: {(yv == 1).sum():,} | prefix of normal: {(va_pref & (yv == 1)).sum():,} "
      f"({(va_pref & (yv == 1)).sum() / (yv == 1).sum():.4f})")
Lt, Lv = D['test']['L'], D['val']['L']
print(f"  session length (test): normal median {np.median(Lt[nm]):.0f} [IQR {np.percentile(Lt[nm],25):.0f}-"
      f"{np.percentile(Lt[nm],75):.0f}] | anomalous median {np.median(Lt[an]):.0f} "
      f"[IQR {np.percentile(Lt[an],25):.0f}-{np.percentile(Lt[an],75):.0f}] | "
      f"prefix-anomaly median {np.median(Lt[an & te_pref]):.0f}")

# length-only detector (direction chosen on validation, threshold tuned on validation F1)
dirs = {'longer=anomalous': 1, 'shorter=anomalous': -1}
best_dir = max(dirs, key=lambda k: roc_auc_score(yv, dirs[k] * Lv))
sv, st = dirs[best_dir] * Lv, dirs[best_dir] * Lt
thr, vf1 = tune_threshold(sv, yv)
pl = (st >= thr).astype(int)
p, r, f1, _ = precision_recall_fscore_support(yt, pl, average='binary', zero_division=0)
len_row = dict(direction=best_dir, val_f1=vf1, test_f1=f1, precision=p, recall=r,
               fpr=((pl == 1) & nm).sum() / nm.sum(), auroc=roc_auc_score(yt, st),
               auprc=average_precision_score(yt, st),
               recall_prefix_anoms=pl[an & te_pref].mean(), recall_other_anoms=pl[an & ~te_pref].mean())
print(f"\n  LENGTH-ONLY detector ({best_dir}, threshold tuned on val): "
      + " ".join(f"{k}={v:.4f}" for k, v in len_row.items() if k != 'direction'))
pd.DataFrame([len_row]).to_csv(os.path.join(REV_DIR, 'R2_04_length_only_baseline.csv'), index=False)

# recall by anomaly type for every saved Cell-3 run
sub_masks = {'prefix_anoms': nm | (an & te_pref), 'other_anoms': nm | (an & ~te_pref)}
rows = []
for cond in CONDITIONS:
    for ep in EVAL_EPOCHS:
        for s in SEEDS:
            f = os.path.join(PRED_DIR, f'HDFS_lstm_{cond}_seed{s}_ep{ep}.npz')
            if not os.path.exists(f): continue
            z = np.load(f); ts = z['test_scores'].astype(int); K = int(z['K']); pred = (ts > K).astype(int)
            rows.append(dict(condition=cond, epoch=ep, seed=s, K=K,
                             recall_prefix=pred[an & te_pref].mean(), recall_other=pred[an & ~te_pref].mean(),
                             auroc_prefix=roc_auc_score(yt[sub_masks['prefix_anoms']], ts[sub_masks['prefix_anoms']]),
                             auroc_other=roc_auc_score(yt[sub_masks['other_anoms']], ts[sub_masks['other_anoms']]),
                             fpr=pred[nm].mean()))
mech = pd.DataFrame(rows)
mech.to_csv(os.path.join(REV_DIR, 'R2_04_recall_by_anomaly_type.csv'), index=False)
print("\n  Saved Cell-3 LSTM runs, recall split by anomaly type (mean ± sd over seeds):")
agg = mech.groupby(['condition', 'epoch']).agg(
    runs=('seed', 'nunique'), recall_prefix=('recall_prefix', 'mean'), sd_prefix=('recall_prefix', 'std'),
    recall_other=('recall_other', 'mean'), sd_other=('recall_other', 'std'),
    auroc_prefix=('auroc_prefix', 'mean'), auroc_other=('auroc_other', 'mean'), fpr=('fpr', 'mean')).reset_index()
print(agg.round(4).to_string(index=False))

# one worked example: most frequent prefix anomaly, shown under each condition
ex_idx = np.where(an & te_pref)[0]
if len(ex_idx):
    top_b, top_n = Counter(seq('test', i).tobytes() for i in ex_idx).most_common(1)[0]   # Counter keeps raw bytes
    top = np.frombuffer(top_b, dtype=np.int64); l = len(top)
    print(f"\n  Example: most frequent prefix anomaly occurs {top_n} times in test, length {l}")
    print(f"    semantic order      : {top.tolist()}")
    print(f"    shuffled_fixed order: {top[master[master < l]].tolist()}")
print(f"\n  Part A finished in {time.time() - t0:.0f}s")

# ================================================================================
# PART B — LSTM with explicit END-OF-SESSION target (HDFS, 3 conditions x 15 seeds)
# ================================================================================
class DeepLogLSTM(nn.Module):
    def __init__(self, V, n_out):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 16, padding_idx=0)       # 0 pad, 1..V templates, V+1 START
        self.lstm = nn.LSTM(16, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, n_out)                          # classes 0..V-1 templates, V = EOS
    def forward(self, x):
        o, _ = self.lstm(self.emb(x)); return self.fc(o)

def lm_arrays_eos(X, L, V):
    n, T = X.shape
    pos = np.arange(T + 1)[None, :]
    inp = np.zeros((n, T + 1), np.int64); inp[:, 0] = V + 1; inp[:, 1:] = X
    inp = np.where(pos <= L[:, None], inp, 0)
    Xp = np.concatenate([X, np.zeros((n, 1), np.int64)], 1)
    tgt = np.where(pos < L[:, None], Xp - 1, np.where(pos == L[:, None], V, -100))
    return inp, tgt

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

# array sanity gate
_i, _t = lm_arrays_eos(D['test']['X'][:2000], D['test']['L'][:2000], V)
Ls = D['test']['L'][:2000]
g1 = np.array_equal((_t != -100).sum(1), Ls + 1)
g2 = all(_t[i, Ls[i]] == V for i in range(len(Ls)))
g3 = all(np.array_equal(_t[i, :Ls[i]], D['test']['X'][i, :Ls[i]] - 1) for i in range(len(Ls)))
g4 = all(np.array_equal(_i[i, 1:Ls[i] + 1], D['test']['X'][i, :Ls[i]]) and _i[i, 0] == V + 1 for i in range(len(Ls)))
print("\n" + "=" * 120)
print(f"PART B  GATE EOS arrays (targets = L+1, last = EOS, targets/inputs aligned): "
      f"{'PASS' if (g1 and g2 and g3 and g4) else 'FAIL'}")
if not (g1 and g2 and g3 and g4): raise SystemExit("STOP: EOS array construction wrong -- paste output back.")
del _i, _t

done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    done = set(map(tuple, prev.loc[prev['epoch'] == max(EVAL_EPOCHS), KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)
if os.path.exists(EP_CSV):
    e = pd.read_csv(EP_CSV)
    e[e[KEY].apply(tuple, axis=1).isin(done)].to_csv(EP_CSV, index=False)
print(f"EOS runs already complete: {len(done)}")
print("=" * 120)

masks_eos = dict(masks); masks_eos.update(sub_masks)
N_OUT = V + 1

def run_one(cond, seed, Xin, Xtg, va, te):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DeepLogLSTM(V, N_OUT).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    gen = torch.Generator().manual_seed(seed)
    n = Xin.shape[0]; t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xin[idx]).reshape(-1, N_OUT), Xtg[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        ep_row = dict(dataset='HDFS', arch='lstm_eos', condition=cond, seed=seed, epoch=ep,
                      train_loss=tot / nb, val_loss=np.nan)
        if ep in EVAL_EPOCHS:
            vs, vloss = score_and_loss(model, *va); ts, _ = score_and_loss(model, *te)
            K, vf1 = tune_K(vs, yv, N_OUT); pred = (ts > K).astype(int)
            ep_row['val_loss'] = vloss
            out = []
            for sub, m in masks_eos.items():
                r = {c: np.nan for c in COLS}
                r.update(dict(dataset='HDFS', arch='lstm_eos', condition=cond, seed=seed, epoch=ep, subset=sub,
                              **metrics(yt, pred, ts.astype(float), m), K=K, val_f1=vf1, val_loss=vloss,
                              train_loss=tot / nb, secs=time.time() - t0))
                out.append(r)
            append_csv(RES_CSV, out, COLS)
            np.savez_compressed(os.path.join(PRED_DIR, f'HDFS_lstm_eos_{cond}_seed{seed}_ep{ep}.npz'),
                                val_scores=vs.astype(np.int16), test_scores=ts.astype(np.int16), K=K)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'HDFS_lstm_eos_{cond}_seed{seed}_ep{ep}.pt'))
            f, nv = out[0], out[1]
            rp = pred[an & te_pref].mean(); ro = pred[an & ~te_pref].mean()
            print(f"  HDFS {cond:16s} +EOS seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} P={f['precision']:.4f} "
                  f"R={f['recall']:.4f} FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} K={K} val_loss={vloss:.4f} | "
                  f"recall prefix/other={rp:.3f}/{ro:.3f} | exact-novel F1={nv['f1']:.4f}  ({time.time()-t0:.0f}s)")
        append_csv(EP_CSV, [ep_row], EP_COLS)
    del model, opt; torch.cuda.empty_cache()

nmask = D['train']['y'] == 0
for cond in CONDITIONS:
    todo = [s for s in SEEDS if ('HDFS', 'lstm_eos', cond, s) not in done]
    if not todo: continue
    C = apply_condition(D, cond, master)
    tr_in, tr_tg = lm_arrays_eos(C['train'][nmask], D['train']['L'][nmask], V)
    va = lm_arrays_eos(C['val'], D['val']['L'], V); te = lm_arrays_eos(C['test'], D['test']['L'], V)
    Xin, Xtg = torch.from_numpy(tr_in).to(dev), torch.from_numpy(tr_tg).to(dev)
    print(f"-- HDFS {cond} +EOS: train(normal-only)={tr_in.shape}, seeds to run={len(todo)}")
    for seed in todo:
        run_one(cond, seed, Xin, Xtg, va, te)
    del Xin, Xtg, C, tr_in, tr_tg; torch.cuda.empty_cache()

# ================================================================================
# SUMMARY — no-EOS (Cell 3) vs EOS (this cell), HDFS
# ================================================================================
eos = pd.read_csv(RES_CSV)
both = pd.concat([lstm[lstm.dataset == 'HDFS'], eos], ignore_index=True)
summ = (both[both.subset.isin(['full', 'exact_novel', 'prefix_anoms', 'other_anoms'])]
        .groupby(['arch', 'condition', 'epoch', 'subset'])
        .agg(runs=('seed', 'nunique'), n_anom=('n_anom', 'first'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
             recall=('recall', 'mean'), fpr=('fpr', 'mean'), auroc=('auroc', 'mean'), auprc=('auprc', 'mean'))
        .reset_index())
print("\n" + "=" * 120); print("SUMMARY — HDFS LSTM without EOS (Cell 3) vs with EOS (Cell 4)"); print("=" * 120)
print(summ.round(4).to_string(index=False))
summ.to_csv(os.path.join(REV_DIR, 'R2_04_eos_summary.csv'), index=False)
