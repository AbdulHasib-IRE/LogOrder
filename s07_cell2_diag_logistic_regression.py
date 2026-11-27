# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 7 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 2-DIAG — Why does BGL Logistic Regression give 0.813259 (published 0.811918)?
# Checks: library versions, solver convergence at max_iter=2000, effect of more
# iterations and of feature scaling. Diagnostic only -- writes nothing.
# ================================================================================
import os, pickle, time, warnings
import numpy as np, pandas as pd, scipy, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score

PROCESSED_DIR = '/content/drive/MyDrive/Research/LogOrderAblation/For Journal/data/processed'
print(f"numpy {np.__version__} | scipy {scipy.__version__} | scikit-learn {sklearn.__version__}")
print("Paper-era versions recorded in LogOrderAblation.ipynb Cell 1: numpy 2.0.2 | scipy 1.16.3 | scikit-learn 1.6.1\n")

def load_bgl_xy():
    parts = [pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']]
    w = pd.concat(parts, ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
    w['chunk'] = pd.cut(w.index, bins=10, labels=False)
    out = {}
    for s, ch in {'train': (0, 2, 3, 4, 5, 6, 9), 'test': (7, 8)}.items():
        d = w[w['chunk'].isin(ch)].reset_index(drop=True)
        X = np.stack([np.bincount(np.asarray(q[:100]) - 1, minlength=527) for q in d['template_seq'].values]).astype(np.float32)
        out[s] = (X, d['label_binary'].values.astype(int))
    return out

def load_hdfs_xy():
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
        reps = pickle.load(f)['representations']
    return {s: (reps[s]['freq'].astype(np.float32), np.asarray(reps[s]['labels']).astype(int)) for s in ['train', 'test']}

def fit_eval(name, model, D):
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(*D['train'])
    conv_warn = any(issubclass(x.category, ConvergenceWarning) for x in w)
    lr = model[-1] if hasattr(model, 'steps') else model
    f1 = f1_score(D['test'][1], model.predict(D['test'][0]))
    print(f"  {name:38s} n_iter={int(lr.n_iter_[0]):>5}  converged={'NO ' if conv_warn else 'yes'}  "
          f"test F1={f1:.6f}  ({time.time()-t0:.0f}s)")
    return f1

for ds, loader, published in [('BGL', load_bgl_xy, 0.811918), ('HDFS', load_hdfs_xy, 0.995959)]:
    D = loader()
    print("=" * 100); print(f"{ds}  (published LR F1 = {published})"); print("=" * 100)
    fit_eval("A: as published (max_iter=2000)", LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42), D)
    fit_eval("B: same, max_iter=20000", LogisticRegression(class_weight='balanced', max_iter=20000, random_state=42), D)
    fit_eval("C: StandardScaler + max_iter=2000", make_pipeline(StandardScaler(),
             LogisticRegression(class_weight='balanced', max_iter=2000, random_state=42)), D)
    del D

print("\nReading the result:")
print("  If A says converged=NO on BGL: the published 0.811918 came from an unconverged fit, whose exact")
print("  stopping point depends on library numerics -- so 0.813259 vs 0.811918 is not a data problem.")
print("  B and C show what a properly converged Logistic Regression gives.")

print()
# [Colab shell line, kept as a comment; install packages from requirements.txt] !nvidia-smi --query-gpu=name,memory.total --format=csv || echo "NO GPU ATTACHED"
