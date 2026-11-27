# ================================================================================
# s00 — FRESH START: prepare the processed-data folder from the raw logs and this release (Colab, CPU, ~10 min).
#
# Why this script exists. Scripts s01 (Cell 0A) and s02-s03 (Cells 0B, 0B-CHECK) were written to rebuild the
# processed HDFS and BGL data and check the rebuild against files kept from the conference phase of this project.
# A new user does not have those files. This script supplies them:
#   (1) HDFS: copies HDFS_template_dict_th0.4.csv from this release to processed/template_dict_th0.4.csv,
#       which is the one reference file s01 reads. Then run s01 as it is; it rebuilds and saves all HDFS files.
#   (2) BGL : runs the Cell 0B pipeline unchanged (download, Drain3 sim_th 0.4 on the Content field, dump-fragment
#       collapse, 100-line windows, chronological 70/15/15 split, dense id remap) and checks the result against
#       the released files BGL_template_dict_th0.4.csv, BGL_template_dict_collapsed_th0.4.csv, BGL_splits.csv and
#       BGL_id_remapping.csv. If every check passes it saves every BGL file the later scripts read:
#       bgl_sessions_full/train/val/test.pkl, bgl_sessions_summary.csv, bgl_id_remapping.pkl and both dictionaries.
#       With this script, skip s02 and s03 (they need the conference-phase files).
# Thunderbird needs nothing from here: s14 (Cell 8A) downloads and parses it itself.
#
# Usage in Colab: upload this release folder (or at least the CSV files named above) to RELEASE_DIR on Drive,
# then run this script as one notebook cell. Nothing is overwritten unless every check passes.
# Note: the 'old_max_id' entry of bgl_id_remapping.pkl is set to the largest collapsed template id; no script
# reads it. Every other saved object is built by the Cell 0B code.
# ================================================================================
import os, re, io, time, pickle, shutil, tarfile, urllib.request

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

import numpy as np
import pandas as pd
from importlib.metadata import version
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

ROOT = os.environ.get('LOGORDER_ROOT', '/content/drive/MyDrive/Research/LogOrderAblation')
RELEASE_DIR = os.environ.get('LOGORDER_RELEASE', os.path.join(ROOT, 'release'))   # folder holding this release's CSV files
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed'); os.makedirs(PROCESSED_DIR, exist_ok=True)
LOCAL = os.environ.get('LOGORDER_LOCAL', '/content/bgl_raw'); os.makedirs(LOCAL, exist_ok=True)
BGL_URL = "https://zenodo.org/record/3227177/files/BGL.tar.gz"
EXPECT = dict(lines=4_747_963, anomalous_lines=348_460, raw_templates=1823, dump_templates=1297, remapped_lines=13_049,
              collapsed_vocab=527, windows=47_480, anomalous_windows=4_803, split=(33_236, 7_122, 7_122),
              split_anomalies=(3_370, 631, 802))
print("drain3 version:", version("drain3"), "| release folder:", RELEASE_DIR)

# ---------------- (1) HDFS reference file for s01 ----------------
src = os.path.join(RELEASE_DIR, 'HDFS_template_dict_th0.4.csv')
dst = os.path.join(PROCESSED_DIR, 'template_dict_th0.4.csv')
if not os.path.exists(src): raise SystemExit(f"STOP: {src} not found -- upload the release CSV files to RELEASE_DIR.")
if not os.path.exists(dst): shutil.copy2(src, dst); print("HDFS: copied template dictionary for s01 ->", dst)
else: print("HDFS: template dictionary already present ->", dst)

# ---------------- (2) BGL: Cell 0B pipeline, checked against the release ----------------
rel = {k: os.path.join(RELEASE_DIR, f) for k, f in [('raw', 'BGL_template_dict_th0.4.csv'),
                                                     ('coll', 'BGL_template_dict_collapsed_th0.4.csv'),
                                                     ('splits', 'BGL_splits.csv'), ('remap', 'BGL_id_remapping.csv')]}
for p in rel.values():
    if not os.path.exists(p): raise SystemExit(f"STOP: {p} not found -- upload the release CSV files to RELEASE_DIR.")

t0 = time.time()
tar_path = os.path.join(LOCAL, 'BGL.tar.gz')
if not os.path.exists(tar_path):
    urllib.request.urlretrieve(BGL_URL, tar_path)
with tarfile.open(tar_path, 'r:gz') as tar:
    tar.extractall(path=LOCAL)
log_path = os.path.join(LOCAL, 'BGL.log')
print(f"STEP 1: BGL.log {os.path.getsize(log_path)/(1024*1024):.2f} MB, {time.time()-t0:.0f}s")

def parse_bgl_line(line):                                   # Cell 0B, unchanged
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
raw_dict = pd.DataFrame([(c.cluster_id, c.get_template()) for c in miner.drain.clusters],
                        columns=['template_id', 'template_str']).sort_values('template_id').reset_index(drop=True)

def looks_like_dump_fragment(template_str):                 # Cell 0B, unchanged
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

labels_arr = np.asarray(labels, dtype=np.int64); line_idx_arr = np.asarray(line_idx, dtype=np.int64)
recs = []
n = len(collapsed)
for start in range(0, n, 100):                              # Cell 0B, unchanged
    end = min(start + 100, n)
    if end - start < 50:
        continue
    recs.append({"window_idx": start // 100, "template_seq": collapsed[start:end].tolist(),
                 "label_binary": int(labels_arr[start:end].max()), "window_length": end - start,
                 "start_line_idx": int(line_idx_arr[start])})
full = pd.DataFrame(recs)
full = full.sort_values('window_idx').reset_index(drop=True)
nt = len(full); n_tr = int(nt * 0.70); n_va = int(nt * 0.15)
tr, va, te = full.iloc[:n_tr].copy(), full.iloc[n_tr:n_tr+n_va].copy(), full.iloc[n_tr+n_va:].copy()
all_ids = set()
for df_ in (tr, va, te):
    for s in df_['template_seq'].values: all_ids.update(s)
id_remap = {old: new for new, old in enumerate(sorted(all_ids), start=1)}
for df_ in (tr, va, te):
    df_['template_seq'] = df_['template_seq'].apply(lambda s: [id_remap[t] for t in s])
summary_new = full[["window_idx", "label_binary", "window_length", "start_line_idx"]]

# ---------------- checks against the release ----------------
def csv_roundtrip(df):                                      # the dictionaries were saved with to_csv and read back
    buf = io.StringIO(); df.to_csv(buf, index=False); buf.seek(0); return pd.read_csv(buf)
def same_dict(a, b):
    return (len(a) == len(b) and (a['template_id'].values == b['template_id'].values).all() and
            (a['template_str'].fillna('').astype(str).values == b['template_str'].fillna('').astype(str).values).all())
rel_raw, rel_coll = pd.read_csv(rel['raw']), pd.read_csv(rel['coll'])
rel_splits = pd.read_csv(rel['splits']).sort_values('start_line_idx').reset_index(drop=True)
rel_remap = pd.read_csv(rel['remap'])
mine = full[['start_line_idx', 'window_length', 'label_binary']].copy()
mine['split_chronological'] = np.where(mine.index < n_tr, 'train', np.where(mine.index < n_tr + n_va, 'val', 'test'))
mine = mine.sort_values('start_line_idx').reset_index(drop=True)
checks = {
    f"raw lines == {EXPECT['lines']:,} and 0 failed splits": len(tids) == EXPECT['lines'] and failed == 0,
    f"anomalous lines == {EXPECT['anomalous_lines']:,}": int(labels_arr.sum()) == EXPECT['anomalous_lines'],
    f"raw dictionary ({EXPECT['raw_templates']:,}) identical to release after CSV round trip":
        len(raw_dict) == EXPECT['raw_templates'] and same_dict(csv_roundtrip(raw_dict), rel_raw),
    f"dump templates {EXPECT['dump_templates']:,} / lines remapped {EXPECT['remapped_lines']:,}":
        len(dump_ids) == EXPECT['dump_templates'] and n_remapped == EXPECT['remapped_lines'],
    f"collapsed dictionary ({EXPECT['collapsed_vocab']}) identical to release":
        len(coll_dict) == EXPECT['collapsed_vocab'] and same_dict(csv_roundtrip(coll_dict), rel_coll),
    f"windows {EXPECT['windows']:,} / anomalous {EXPECT['anomalous_windows']:,}":
        len(full) == EXPECT['windows'] and int(full['label_binary'].sum()) == EXPECT['anomalous_windows'],
    "every window (start line, length, label, chronological split) identical to BGL_splits.csv":
        len(mine) == len(rel_splits) and all((mine[c].values == rel_splits[c].values).all()
                                             for c in ['start_line_idx', 'window_length', 'label_binary', 'split_chronological']),
    "split sizes and anomalies": (len(tr), len(va), len(te)) == EXPECT['split'] and
        (int(tr['label_binary'].sum()), int(va['label_binary'].sum()), int(te['label_binary'].sum())) == EXPECT['split_anomalies'],
    "dense id map identical to BGL_id_remapping.csv":
        sorted(id_remap.items()) == [(int(a), int(b)) for a, b in rel_remap[['collapsed_template_id', 'dense_id']].values],
}
print("\nCHECKS against the release:")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")

# ---------------- save only if every check passed ----------------
if all(checks.values()):
    full.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_full.pkl'))          # sparse collapsed ids, as Cell 0B
    tr.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_train.pkl'))           # dense ids, as Cell 0B
    va.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_val.pkl'))             # dense ids (Cell 0B compared these)
    te.to_pickle(os.path.join(PROCESSED_DIR, 'bgl_sessions_test.pkl'))
    summary_new.to_csv(os.path.join(PROCESSED_DIR, 'bgl_sessions_summary.csv'), index=False)
    raw_dict.to_csv(os.path.join(PROCESSED_DIR, 'bgl_template_dict_th0.4.csv'), index=False)
    coll_dict.to_csv(os.path.join(PROCESSED_DIR, 'bgl_template_dict_collapsed_th0.4.csv'), index=False)
    with open(os.path.join(PROCESSED_DIR, 'bgl_id_remapping.pkl'), 'wb') as f:
        pickle.dump({'new_vocab_size': len(id_remap), 'old_max_id': int(max(all_ids)), 'old_to_new': id_remap}, f)
    print("\nALL CHECKS PASSED -- saved the BGL files to", PROCESSED_DIR)
    print("Next: run s01 (HDFS), skip s02-s03, then continue from s04.")
else:
    print("\nSTOP: at least one check FAILED -- nothing was saved for BGL.")
