# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 20 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 11C — Random forest on the sensitivity data of Cell 11A (CPU runtime; no GPU needed).
#   The order-free reference of the main study (event-count vector, RandomForest 200 trees, depth 20,
#   class_weight='balanced', default 0.5 rule; Cell 2), repeated on every Cell 11A variant:
#     BGL  : sim_th 0.3 / 0.5 with 100-line windows; sim_th 0.4 with 20-, 50-, 200-line windows
#     HDFS : sim_th 0.3 / 0.5
#   Counts do not depend on order, so there is one condition. 5 seeds (42, 123, 2026, 5, 7).
#   Gate first: the main BGL forest (seed 42) is rebuilt from the saved windows and must give the
#   published F1 0.919487, which shows this machine reproduces Cell 2 exactly.
#   Restart-safe: every finished (variant, seed) is skipped.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
SENS_DIR = os.path.join(ROOT, 'For Journal', 'data', 'sensitivity')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'preds'); os.makedirs(PRED_DIR, exist_ok=True)
RES_CSV = os.path.join(REV_DIR, 'R2_11c_rf_sens_results.csv')
SEEDS = [42, 123, 2026, 5, 7]
VARIANTS = [('BGL_th0.3_W100', 'BGL'), ('BGL_th0.5_W100', 'BGL'), ('BGL_th0.4_W20', 'BGL'), ('BGL_th0.4_W50', 'BGL'),
            ('BGL_th0.4_W200', 'BGL'), ('HDFS_th0.3', 'HDFS'), ('HDFS_th0.5', 'HDFS')]
COLS = ['variant', 'dataset', 'arm', 'seed', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1', 'fpr', 'fp',
        'auroc', 'auprc', 'secs']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
print("scikit-learn", sklearn.__version__, "| numpy", np.__version__, "| CPU cores", os.cpu_count())

def counts(X, L, V):
    F = np.zeros((len(L), V), dtype=np.float32)
    rows = np.repeat(np.arange(len(L)), L)
    cols = np.concatenate([X[i, :L[i]] for i in range(len(L))]) - 1
    np.add.at(F, (rows, cols), 1)
    return F

def build(X_by_split, L_by_split, y_by_split, V):
    D = {s: dict(F=counts(X_by_split[s], L_by_split[s], V), y=y_by_split[s],
                 exact=[X_by_split[s][i, :L_by_split[s][i]].tobytes() for i in range(len(y_by_split[s]))])
         for s in ['train', 'val', 'test']}
    tr_exact, tr_multi = set(D['train']['exact']), set(f.tobytes() for f in D['train']['F'])
    te = D['test']
    masks = {'full': np.ones(len(te['y']), bool),
             'exact_novel': np.array([k not in tr_exact for k in te['exact']]),
             'multiset_novel': np.array([f.tobytes() not in tr_multi for f in te['F']])}
    return D, masks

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

def fit_rf(D, seed):
    t1 = time.time()
    m = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced',
                               random_state=seed, n_jobs=-1).fit(D['train']['F'], D['train']['y'])
    return m.predict(D['test']['F']), m.predict_proba(D['test']['F'])[:, 1], time.time() - t1

# ---------------------------- gate: main BGL forest, seed 42 ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    n_sub = prev.groupby(['variant', 'seed']).subset.nunique()
    done = set(n_sub[n_sub == 3].index)                                                     # all three subsets written
    prev[prev[['variant', 'seed']].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)   # drop half-written runs
print(f"runs already complete: {len(done)} of {len(VARIANTS) * len(SEEDS)}")
if len(done) < len(VARIANTS) * len(SEEDS):
    parts = [pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']]
    w = pd.concat(parts, ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
    w['chunk'] = pd.cut(w.index, bins=10, labels=False)
    Xs, Ls, ys = {}, {}, {}
    for s, ch in {'train': (0, 2, 3, 4, 5, 6, 9), 'val': (1,), 'test': (7, 8)}.items():
        d = w[w['chunk'].isin(ch)].reset_index(drop=True)
        Ls[s] = np.array([min(len(q), 100) for q in d['template_seq'].values])
        Xs[s] = np.zeros((len(d), 100), dtype=np.int64)
        for i, q in enumerate(d['template_seq'].values): Xs[s][i, :Ls[s][i]] = np.asarray(q[:100])
        ys[s] = d['label_binary'].values.astype(int)
    D, masks = build(Xs, Ls, ys, 527)
    pred, score, secs = fit_rf(D, 42)
    f1 = metrics(D['test']['y'], pred, score, masks['full'])['f1']
    ok = abs(f1 - 0.919487) < 1e-6
    print(f"GATE main BGL random forest seed 42: F1 {f1:.6f} vs published 0.919487 ({secs:.0f}s): {'PASS' if ok else 'FAIL'}")
    if not ok: raise SystemExit("STOP: this machine does not reproduce Cell 2 -- paste output back.")
    del D, w, parts, Xs

# ---------------------------- runs ----------------------------
t_all = time.time()
for variant, ds in VARIANTS:
    todo = [s for s in SEEDS if (variant, s) not in done]
    if not todo:
        print(f"{variant}: all seeds done"); continue
    t0 = time.time()
    z = np.load(os.path.join(SENS_DIR, variant + '.npz')); V = int(z['V'])
    D, masks = build({s: z[f'X_{s}'].astype(np.int64) for s in ['train', 'val', 'test']},
                     {s: z[f'L_{s}'].astype(np.int64) for s in ['train', 'val', 'test']},
                     {s: z[f'y_{s}'].astype(int) for s in ['train', 'val', 'test']}, V)
    ok = all(int(D[s]['F'].sum()) == int(z[f'L_{s}'].sum()) for s in ['train', 'val', 'test'])
    print("=" * 110)
    print(f"{variant}: V={V}, features built in {time.time()-t0:.0f}s, test {len(D['test']['y']):,} (anomalous "
          f"{int(D['test']['y'].sum()):,}), multiset-novel {int(masks['multiset_novel'].sum()):,} | "
          f"GATE counts sum to sequence lengths: {'PASS' if ok else 'FAIL'}")
    if not ok: raise SystemExit("STOP: count features wrong -- paste output back.")
    for seed in todo:
        pred, score, secs = fit_rf(D, seed)
        np.savez_compressed(os.path.join(PRED_DIR, f'SENS_{variant}_random_forest_seed{seed}.npz'),
                            pred=pred.astype(np.int8), score=score.astype(np.float32))
        rows = []
        for sub, m in masks.items():
            r = {c: np.nan for c in COLS}
            r.update(dict(variant=variant, dataset=ds, arm='random_forest', seed=seed, subset=sub,
                          **metrics(D['test']['y'], pred, score, m), secs=secs))
            rows.append(r)
        pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
        f = rows[0]
        print(f"  {variant:15s} random_forest seed {seed:>4}: F1={f['f1']:.4f} P={f['precision']:.4f} R={f['recall']:.4f} "
              f"FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} | exact-novel F1={rows[1]['f1']:.4f} | "
              f"multiset-novel F1={rows[2]['f1']:.4f}  ({secs:.0f}s)")
    del D, z

# ---------------------------- summary, with the main-study forest for the same seeds ----------------------------
res = pd.read_csv(RES_CSV)
m2 = pd.read_csv(os.path.join(REV_DIR, 'R2_02_orderfree_baselines.csv'))
m2 = m2[(m2.arm == 'random_forest') & m2.seed.isin(SEEDS)].copy()
m2['variant'] = m2.dataset.map({'BGL': 'BGL_th0.4_W100 (main)', 'HDFS': 'HDFS_th0.4 (main)'})
allr = pd.concat([res, m2[[c for c in res.columns if c in m2.columns]]], ignore_index=True)
piv = allr.pivot_table(index='variant', columns='subset', values=['f1', 'auroc'], aggfunc='mean')
piv.columns = [f'{a}_{b}' for a, b in piv.columns]
piv = piv[['f1_full', 'f1_exact_novel', 'f1_multiset_novel', 'auroc_full']].join(allr.groupby('variant').seed.nunique().rename('seeds'))
print("\n" + "=" * 110)
print("SUMMARY — random forest, mean over the same 5 seeds")
print("=" * 110)
print(piv.round(4).to_string())
piv.to_csv(os.path.join(REV_DIR, 'R2_11c_rf_sens_summary.csv'))
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
