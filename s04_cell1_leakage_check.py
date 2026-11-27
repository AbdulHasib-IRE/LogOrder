# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 4 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 1 — Train/test leakage check: exact-sequence and template-multiset
# duplicates across splits, HDFS + BGL (balanced block-chunk split).
# CPU only, no training. Reads existing processed files; writes to revision_R2/.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, pickle, time
import numpy as np
import pandas as pd
from collections import defaultdict

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
JOURNAL_DIR = os.path.join(ROOT, 'For Journal')
PROCESSED_DIR = os.path.join(JOURNAL_DIR, 'data', 'processed')
REV_DIR = os.path.join(JOURNAL_DIR, 'revision_R2')
os.makedirs(REV_DIR, exist_ok=True)

def leak_report(dataset, splits):
    """splits: dict split -> (list of exact-seq bytes keys, list of multiset bytes keys, labels array)"""
    tr_exact, tr_multi, tr_lab = splits['train']
    exact_map, multi_map = defaultdict(set), defaultdict(set)
    for e, m, l in zip(tr_exact, tr_multi, tr_lab):
        exact_map[e].add(int(l)); multi_map[m].add(int(l))
    rows = []
    for split in ['val', 'test']:
        ex, mu, lab = splits[split]
        lab = np.asarray(lab).astype(int)
        e_hit = np.array([k in exact_map for k in ex])
        e_same = np.array([(k in exact_map) and (int(l) in exact_map[k]) for k, l in zip(ex, lab)])
        e_conflict = np.array([(k in exact_map) and (int(l) not in exact_map[k]) for k, l in zip(ex, lab)])
        m_hit = np.array([k in multi_map for k in mu])
        m_same = np.array([(k in multi_map) and (int(l) in multi_map[k]) for k, l in zip(mu, lab)])
        for grp, mask in [('all', np.ones(len(lab), bool)), ('normal', lab == 0), ('anomalous', lab == 1)]:
            n = int(mask.sum())
            if n == 0: continue
            rows.append({
                'dataset': dataset, 'split': split, 'group': grp, 'n_sessions': n,
                'exact_in_train_pct': 100 * e_hit[mask].mean(),
                'exact_same_label_pct': 100 * e_same[mask].mean(),
                'exact_label_conflict_pct': 100 * e_conflict[mask].mean(),
                'multiset_in_train_pct': 100 * m_hit[mask].mean(),
                'multiset_same_label_pct': 100 * m_same[mask].mean(),
                'unique_exact_seqs': len(set(np.array(ex, dtype=object)[mask])),
            })
    return rows

all_rows = []

# ---------------------------- HDFS ----------------------------
t0 = time.time()
print("="*90); print("HDFS: loading representations.pkl (~1 GB, 30-60 s)"); print("="*90)
with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
    hd = pickle.load(f)
reps = hd['representations']
hdfs_splits = {}
for split in ['train', 'val', 'test']:
    r = reps[split]
    ordered, lengths, freq, labels = r['ordered'], r['seq_lengths'], r['freq'], r['labels']
    exact = [ordered[i, :int(lengths[i])].astype(np.int64).tobytes() for i in range(len(labels))]
    multi = [np.ascontiguousarray(freq[i]).tobytes() for i in range(len(labels))]
    hdfs_splits[split] = (exact, multi, np.asarray(labels))
    print(f"  {split:5s}: {len(labels):,} sessions, anomaly rate {np.mean(labels):.4f}")
all_rows += leak_report('HDFS', hdfs_splits)
del hd, reps, hdfs_splits
print(f"  HDFS done in {time.time()-t0:.1f}s")

# ---------------------------- BGL (balanced block-chunk) ----------------------------
t0 = time.time()
print(); print("="*90); print("BGL: rebuilding balanced block-chunk split (verified 33,236 / 4,748 / 9,496)"); print("="*90)
parts = [pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']]
w = pd.concat(parts, ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
assert len(w) == 47480, "Window count mismatch -- STOP"
with open(os.path.join(PROCESSED_DIR, 'bgl_id_remapping.pkl'), 'rb') as f:
    V = pickle.load(f)['new_vocab_size']
assert V == 527, "Vocabulary mismatch -- STOP"
w['chunk'] = pd.cut(w.index, bins=10, labels=False)
chunk_sets = {'train': (0, 2, 3, 4, 5, 6, 9), 'val': (1,), 'test': (7, 8)}
bgl_splits = {}
for split, ch in chunk_sets.items():
    d = w[w['chunk'].isin(ch)].reset_index(drop=True)
    exact, multi = [], []
    for seq in d['template_seq'].values:
        a = np.asarray(seq[:100], dtype=np.int64)
        exact.append(a.tobytes())
        multi.append(np.bincount(a - 1, minlength=V).astype(np.int32).tobytes())
    bgl_splits[split] = (exact, multi, d['label_binary'].values)
    print(f"  {split:5s}: {len(d):,} windows, anomaly rate {d['label_binary'].mean():.4f}")
sizes = tuple(len(bgl_splits[s][2]) for s in ['train', 'val', 'test'])
assert sizes == (33236, 4748, 9496), f"Split sizes {sizes} do not match verified split -- STOP"
all_rows += leak_report('BGL', bgl_splits)
print(f"  BGL done in {time.time()-t0:.1f}s")

# ---------------------------- Report ----------------------------
df = pd.DataFrame(all_rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)
print(); print("="*90); print("LEAKAGE REPORT (percentages of val/test sessions)"); print("="*90)
print(df.round(2).to_string(index=False))
out = os.path.join(REV_DIR, 'R2_01_leakage_check.csv')
df.to_csv(out, index=False)
print(f"\nSaved: {out}")
print("\nColumn guide:")
print("  exact_in_train_pct       : identical event sequence exists in train (what LSTM/attention see)")
print("  exact_same_label_pct     : ...and a train copy carries the same label")
print("  exact_label_conflict_pct : identical sequence exists in train but only with the OTHER label")
print("  multiset_in_train_pct    : identical template counts exist in train (what RF/LogReg see)")
print("  multiset_same_label_pct  : ...and a train copy carries the same label")
