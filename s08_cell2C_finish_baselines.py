# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 8 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 2C — (1) GPU check, (2) finish Cell 2 (BGL Isolation Forest + PCA),
# (3) add scaled Logistic Regression (StandardScaler -> same LR settings) for
# HDFS + BGL. Same results file and columns as Cell 2 (v2). Restart-safe.
# ================================================================================
import subprocess
gpu = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True)
print("GPU:", gpu.stdout.strip() if gpu.returncode == 0 else "NO GPU ATTACHED (fine for this cell -- CPU only)")

from google.colab import drive
drive.mount('/content/drive')

import os, pickle, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'preds'); os.makedirs(PRED_DIR, exist_ok=True)
RES_CSV = os.path.join(REV_DIR, 'R2_02_orderfree_baselines.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
COLS = ['dataset', 'arm', 'seed', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1', 'fpr', 'fp',
        'auroc', 'auprc', 'secs', 'val_f1', 'threshold', 'n_components']
print("scikit-learn:", sklearn.__version__, "| numpy:", np.__version__)

# ---------------------------- data (identical to Cell 2 v2) ----------------------------
def load_hdfs():
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
        reps = pickle.load(f)['representations']
    out = {}
    for s in ['train', 'val', 'test']:
        r = reps[s]
        exact = [r['ordered'][i, :int(r['seq_lengths'][i])].astype(np.int64).tobytes() for i in range(len(r['labels']))]
        out[s] = dict(X=r['freq'].astype(np.float32), y=np.asarray(r['labels']).astype(int), exact=exact)
    return out

def load_bgl():
    parts = [pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']]
    w = pd.concat(parts, ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
    w['chunk'] = pd.cut(w.index, bins=10, labels=False)
    chunks = {'train': (0, 2, 3, 4, 5, 6, 9), 'val': (1,), 'test': (7, 8)}
    out = {}
    for s, ch in chunks.items():
        d = w[w['chunk'].isin(ch)].reset_index(drop=True)
        seqs = [np.asarray(q[:100], dtype=np.int64) for q in d['template_seq'].values]
        X = np.stack([np.bincount(a - 1, minlength=527) for a in seqs]).astype(np.float32)
        out[s] = dict(X=X, y=d['label_binary'].values.astype(int), exact=[a.tobytes() for a in seqs])
    assert tuple(len(out[s]['y']) for s in ['train', 'val', 'test']) == (33236, 4748, 9496)
    return out

def novelty_masks(D):
    tr_exact = set(D['train']['exact'])
    tr_multi = set(x.tobytes() for x in D['train']['X'])
    te = D['test']
    return {'full': np.ones(len(te['y']), bool),
            'exact_novel': np.array([k not in tr_exact for k in te['exact']]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in te['X']])}

# ---------------------------- metrics + threshold (identical to Cell 2 v2) ----------------------------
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

def tune_threshold(score, y):
    order = np.argsort(-score, kind='mergesort')
    s, yy = score[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tpk, fpk = tp[last], fp[last]
    prec = tpk / (tpk + fpk); rec = tpk / max(yy.sum(), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    b = int(np.argmax(f1))
    return float(s[last[b]]), float(f1[b])

done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    assert list(prev.columns) == COLS, "Results file columns differ from Cell 2 (v2) -- STOP and paste output."
    done = set(zip(prev['dataset'], prev['arm'], prev['seed']))
print(f"Runs already saved: {len(done)}")

def record(dataset, arm, seed, y, pred, score, masks, **extra):
    np.savez_compressed(os.path.join(PRED_DIR, f'{dataset}_{arm}_seed{seed}.npz'),
                        y=y.astype(np.int8), pred=pred.astype(np.int8), score=score.astype(np.float32))
    rows = []
    for sub, m in masks.items():
        row = {c: np.nan for c in COLS}
        row.update(dict(dataset=dataset, arm=arm, seed=seed, subset=sub, **metrics(y, pred, score, m), **extra))
        rows.append(row)
    pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
    done.add((dataset, arm, seed))
    f = rows[0]
    print(f"  {dataset:4s} {arm:26s} seed {seed:>4}: F1={f['f1']:.4f} P={f['precision']:.4f} R={f['recall']:.4f} "
          f"FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} | exact-novel F1={rows[1]['f1']:.4f} | "
          f"count-novel F1={rows[2]['f1']:.4f}  ({extra.get('secs', 0):.0f}s)")

# ---------------------------- run remaining arms ----------------------------
for dataset, loader in [('HDFS', load_hdfs), ('BGL', load_bgl)]:
    D = loader(); masks = novelty_masks(D)
    tr, va, te = D['train'], D['val'], D['test']
    Xn = tr['X'][tr['y'] == 0]
    print("=" * 110); print(f"{dataset}"); print("=" * 110)

    # Isolation Forest (finishes BGL; HDFS already complete -> skipped)
    for seed in SEEDS:
        if (dataset, 'isolation_forest', seed) in done: continue
        t1 = time.time()
        m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xn)
        vs, ts = -m.score_samples(va['X']), -m.score_samples(te['X'])
        thr, vf1 = tune_threshold(vs, va['y'])
        record(dataset, 'isolation_forest', seed, te['y'], (ts >= thr).astype(int), ts, masks,
               secs=time.time() - t1, val_f1=vf1, threshold=thr)

    # PCA residual (finishes BGL; HDFS already complete -> skipped)
    if (dataset, 'pca_residual', 0) not in done:
        t1 = time.time()
        mu = Xn.mean(0)
        pca = PCA(n_components=0.95, svd_solver='full').fit(Xn - mu)
        def spe(X):
            Z = X - mu
            return ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).sum(1)
        vs, ts = spe(va['X']), spe(te['X'])
        thr, vf1 = tune_threshold(vs, va['y'])
        record(dataset, 'pca_residual', 0, te['y'], (ts >= thr).astype(int), ts, masks,
               secs=time.time() - t1, val_f1=vf1, threshold=thr, n_components=int(pca.n_components_))

    # NEW: scaled Logistic Regression (deterministic -> one run)
    if (dataset, 'logistic_regression_scaled', 42) not in done:
        t1 = time.time()
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)).fit(tr['X'], tr['y'])
        record(dataset, 'logistic_regression_scaled', 42, te['y'], m.predict(te['X']),
               m.predict_proba(te['X'])[:, 1], masks, secs=time.time() - t1)
    del D

# ---------------------------- full summary ----------------------------
res = pd.read_csv(RES_CSV)
summ = (res.groupby(['dataset', 'arm', 'subset'])
           .agg(runs=('seed', 'nunique'), n=('n', 'first'), n_anom=('n_anom', 'first'),
                f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'), precision=('precision', 'mean'),
                recall=('recall', 'mean'), fpr=('fpr', 'mean'), auroc=('auroc', 'mean'), auprc=('auprc', 'mean'))
           .reset_index())
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
print("\n" + "=" * 110); print("SUMMARY — all order-free baselines (mean over seeds; sd blank for single-run arms)"); print("=" * 110)
print(summ.round(4).to_string(index=False))
summ.to_csv(os.path.join(REV_DIR, 'R2_02_orderfree_baselines_summary.csv'), index=False)
expected = {('HDFS', 'random_forest'): 15, ('HDFS', 'logistic_regression'): 1, ('HDFS', 'isolation_forest'): 15,
            ('HDFS', 'pca_residual'): 1, ('HDFS', 'logistic_regression_scaled'): 1,
            ('BGL', 'random_forest'): 15, ('BGL', 'logistic_regression'): 1, ('BGL', 'isolation_forest'): 15,
            ('BGL', 'pca_residual'): 1, ('BGL', 'logistic_regression_scaled'): 1}
counts = res.groupby(['dataset', 'arm'])['seed'].nunique().to_dict()
print("\nCOMPLETENESS CHECK:")
for k, v in expected.items():
    print(f"  {'OK     ' if counts.get(k, 0) == v else 'MISSING'} {k[0]:4s} {k[1]:26s} runs={counts.get(k, 0)}/{v}")
