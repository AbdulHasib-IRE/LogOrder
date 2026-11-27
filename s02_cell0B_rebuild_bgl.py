# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 2 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 0B — Rebuild BGL processed data from raw logs, using the exact pipeline
# from JournalLogOrder.ipynb cells 3–11 and 17 (12-FIX). Gated against every
# surviving BGL file; saves ONLY the missing files, and only if all checks pass.
# ================================================================================
# [Colab shell line, kept as a comment; install packages from requirements.txt] !pip install -q drain3

from google.colab import drive
drive.mount('/content/drive')

import os, re, time, pickle, tarfile, urllib.request, gc
import numpy as np
import pandas as pd
from importlib.metadata import version
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
LOCAL = '/content/bgl_raw'; os.makedirs(LOCAL, exist_ok=True)
print("drain3 version:", version("drain3"))

# ---------------- STEP 1: download + extract (local disk only) ----------------
t0 = time.time()
tar_path = os.path.join(LOCAL, 'BGL.tar.gz')
if not os.path.exists(tar_path):
    urllib.request.urlretrieve("https://zenodo.org/record/3227177/files/BGL.tar.gz", tar_path)
with tarfile.open(tar_path, 'r:gz') as tar:
    tar.extractall(path=LOCAL)
log_path = os.path.join(LOCAL, 'BGL.log')
print(f"STEP 1: BGL.log {os.path.getsize(log_path)/(1024*1024):.2f} MB (journal Cell 3 recorded 708.76 MB), {time.time()-t0:.0f}s")

# ---------------- STEP 2: Drain3 on the Content field (journal Cell 5 logic) ----------------
def parse_bgl_line(line):
    parts = line.rstrip("\n").split(" ", 8)
    if len(parts) < 9:
        return None
    label, timestamp, date, node, time_full, node_repeat, msg_type, component, rest = parts
    rest_parts = rest.split(" ", 1)
    content = rest_parts[1] if len(rest_parts) > 1 else ""
    return label, content

t0 = time.time()
config = TemplateMinerConfig(); config.profiling_enabled = False; config.drain_sim_th = 0.4
miner = TemplateMiner(config=config)
line_idx, labels, tids = [], [], []
failed = 0
with open(log_path, 'r', errors='ignore') as f:
    for i, line in enumerate(f):
        p = parse_bgl_line(line)
        if p is None:
            failed += 1; continue
        tids.append(miner.add_log_message(p[1])["cluster_id"])
        labels.append(0 if p[0] == "-" else 1)
        line_idx.append(i)
print(f"STEP 2: parsed {len(tids):,} lines in {(time.time()-t0)/60:.1f} min, failed splits: {failed}")

# ---------------- GATE A: raw template dictionary vs surviving bgl_template_dict_th0.4.csv ----------------
raw_dict = pd.DataFrame([(c.cluster_id, c.get_template()) for c in miner.drain.clusters],
                        columns=['template_id', 'template_str']).sort_values('template_id').reset_index(drop=True)
old_raw = pd.read_csv(os.path.join(PROCESSED_DIR, 'bgl_template_dict_th0.4.csv'))
raw_match = (len(raw_dict) == len(old_raw) and
             (raw_dict['template_id'].values == old_raw['template_id'].values).all() and
             (raw_dict['template_str'].fillna('').astype(str).values == old_raw['template_str'].fillna('').astype(str).values).all())
print(f"GATE A: raw templates new={len(raw_dict)} saved={len(old_raw)} -> identical: {raw_match}")

# ---------------- STEP 3: collapse dump fragments (journal Cell 7 logic) ----------------
def looks_like_dump_fragment(template_str):
    s = str(template_str)
    if re.search(r'\b(r\d{2}=|fpr\d*=|lr[:=]|cr[:=]|xer[:=]|ctr[:=]|msr[:=]|dear[:=]|esr[:=])', s):
        return True
    tokens = s.split()
    hex_like = sum(1 for t in tokens if re.match(r'^\d{1,2}:[0-9a-fA-F]{6,8}$', t) or re.match(r'^0x[0-9a-fA-F]+$', t))
    return len(tokens) > 0 and hex_like / len(tokens) > 0.5

d = raw_dict.copy()
d['template_str'] = d['template_str'].replace('', np.nan).fillna('<EMPTY_LINE>').astype(str)
d['is_dump'] = d['template_str'].apply(looks_like_dump_fragment)
dump_ids = set(d.loc[d['is_dump'], 'template_id'])
GENERIC_DUMP_ID = int(d['template_id'].max()) + 1
tids_arr = np.asarray(tids, dtype=np.int64)
collapsed = np.where(np.isin(tids_arr, list(dump_ids)), GENERIC_DUMP_ID, tids_arr)
n_remapped = int((collapsed != tids_arr).sum())
coll_dict = pd.concat([d.loc[~d['is_dump'], ['template_id', 'template_str']],
                       pd.DataFrame([{'template_id': GENERIC_DUMP_ID, 'template_str': '<REGISTER_DUMP_FRAGMENT>'}])],
                      ignore_index=True).sort_values('template_id').reset_index(drop=True)
old_coll = pd.read_csv(os.path.join(PROCESSED_DIR, 'bgl_template_dict_collapsed_th0.4.csv'))
coll_match = (len(coll_dict) == len(old_coll) and
              (coll_dict['template_id'].values == old_coll['template_id'].values).all())
print(f"STEP 3: dump templates={len(dump_ids)}, lines remapped={n_remapped:,}, collapsed vocab={len(coll_dict)}, "
      f"ids match saved collapsed dict: {coll_match}")

# ---------------- STEP 4: 100-line windows (journal Cell 10 logic) ----------------
labels_arr = np.asarray(labels, dtype=np.int64); line_idx_arr = np.asarray(line_idx, dtype=np.int64)
recs = []
n = len(collapsed)
for start in range(0, n, 100):
    end = min(start + 100, n)
    if end - start < 50:
        continue
    recs.append({"window_idx": start // 100, "template_seq": collapsed[start:end].tolist(),
                 "label_binary": int(labels_arr[start:end].max()), "window_length": end - start,
                 "start_line_idx": int(line_idx_arr[start])})
full = pd.DataFrame(recs)
chunk = len(full) // 10
chunk_anoms = [int(full['label_binary'].iloc[i*chunk:(i+1)*chunk if i < 9 else len(full)].sum()) for i in range(10)]
print(f"STEP 4: windows={len(full):,}, anomalous={int(full['label_binary'].sum()):,}, per-chunk={chunk_anoms}")

# ---------------- STEP 5: chronological 70/15/15 split + dense remap (journal Cells 11 and 17) ----------------
full = full.sort_values('window_idx').reset_index(drop=True)
nt = len(full); n_tr = int(nt * 0.70); n_va = int(nt * 0.15)
tr, va, te = full.iloc[:n_tr].copy(), full.iloc[n_tr:n_tr+n_va].copy(), full.iloc[n_tr+n_va:].copy()
all_ids = set()
for df_ in (tr, va, te):
    for s in df_['template_seq'].values: all_ids.update(s)
id_remap = {old: new for new, old in enumerate(sorted(all_ids), start=1)}
for df_ in (tr, va, te):
    df_['template_seq'] = df_['template_seq'].apply(lambda s: [id_remap[t] for t in s])
with open(os.path.join(PROCESSED_DIR, 'bgl_id_remapping.pkl'), 'rb') as f:
    saved_map = pickle.load(f)

def same_df(a, b):
    a = a.reset_index(drop=True); b = b.reset_index(drop=True)
    if list(a.columns) != list(b.columns) or len(a) != len(b): return False
    for c in a.columns:
        if c == 'template_seq':
            if not all(list(x) == list(y) for x, y in zip(a[c].values, b[c].values)): return False
        elif not (a[c].values == b[c].values).all(): return False
    return True

old_va = pd.read_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_val.pkl'))
old_te = pd.read_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_test.pkl'))
summary_old = pd.read_csv(os.path.join(PROCESSED_DIR, 'bgl_sessions_summary.csv'))
summary_new = full[["window_idx", "label_binary", "window_length", "start_line_idx"]]

# ---------------- GATE B ----------------
checks = {
    'raw lines == 4,747,963 and 0 failed splits': len(tids) == 4_747_963 and failed == 0,
    'anomalous lines == 348,460': int(labels_arr.sum()) == 348_460,
    'raw template dict identical (1,823)': raw_match and len(raw_dict) == 1823,
    'dump templates 1,297 / lines remapped 13,049': len(dump_ids) == 1297 and n_remapped == 13_049,
    'collapsed vocab 527, ids identical to saved': coll_match and len(coll_dict) == 527,
    'windows 47,480 / anomalous 4,803': len(full) == 47_480 and int(full['label_binary'].sum()) == 4_803,
    'per-chunk anomalies match journal Cell 10': chunk_anoms == [2201, 472, 41, 42, 38, 61, 515, 627, 283, 523],
    'window summary identical to saved bgl_sessions_summary.csv': same_df(summary_new, summary_old),
    'split 33,236/7,122/7,122, anomalies 3,370/631/802':
        (len(tr), len(va), len(te)) == (33_236, 7_122, 7_122) and
        (int(tr['label_binary'].sum()), int(va['label_binary'].sum()), int(te['label_binary'].sum())) == (3_370, 631, 802),
    'dense remap identical to saved bgl_id_remapping.pkl': id_remap == saved_map['old_to_new'] and len(id_remap) == 527,
    'rebuilt val identical to surviving bgl_sessions_val.pkl': same_df(va, old_va),
    'rebuilt test identical to surviving bgl_sessions_test.pkl': same_df(te, old_te),
}
print("\nGATE B:")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")

# ---------------- STEP 6: save ONLY the missing files ----------------
if all(checks.values()):
    full.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_full.pkl'))          # sparse collapsed IDs, as originally saved
    tr.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_train.pkl'))           # dense remapped IDs, as after Cell 17
    print("\nALL GATES PASSED -- saved bgl_sessions_full.pkl and bgl_sessions_train.pkl")
    print("(bgl_sessions_val.pkl / bgl_sessions_test.pkl left untouched -- rebuilt copies are identical)")
else:
    print("\nSTOP: at least one gate FAILED -- nothing was saved. Paste this output back.")
