# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 1 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 0A — Rebuild HDFS processed data from raw logs (exact conference pipeline)
# Gated: saves ONLY if every check matches the conference-phase ground truth.
# Writes to For Journal/data/processed/ under the original filenames.
# ================================================================================
# [Colab shell line, kept as a comment; install packages from requirements.txt] !pip install -q drain3

from google.colab import drive
drive.mount('/content/drive')

import os, re, time, pickle, shutil, tarfile, urllib.request, gc
from array import array
from importlib.metadata import version
import numpy as np
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
LOCAL = '/content/hdfs_raw'; os.makedirs(LOCAL, exist_ok=True)
print("drain3 version:", version("drain3"), "| numpy:", np.__version__, "| pandas:", pd.__version__)

# ---------------- Drive space check (representations.pkl is ~1 GB) ----------------
tot, used, free = shutil.disk_usage('/content/drive/MyDrive')
print(f"Drive free space reported: {free/1e9:.1f} GB")
assert free > 2.5e9, "Less than 2.5 GB free on Drive -- free space before continuing."

# ---------------- STEP 1: download + extract (local disk only) ----------------
t0 = time.time()
tar_path = os.path.join(LOCAL, 'HDFS_1.tar.gz')
if not os.path.exists(tar_path):
    urllib.request.urlretrieve("https://zenodo.org/record/3227177/files/HDFS_1.tar.gz", tar_path)
print(f"STEP 1: archive {os.path.getsize(tar_path)/(1024*1024):.2f} MB (conference: 154.39 MB)")
with tarfile.open(tar_path, 'r:gz') as tar:
    tar.extractall(path=LOCAL)
log_path, label_path = os.path.join(LOCAL, 'HDFS.log'), os.path.join(LOCAL, 'anomaly_label.csv')
print(f"  extracted in {time.time()-t0:.0f}s")

# ---------------- STEP 2: Drain3 parse (identical config: sim_th=0.4, defaults otherwise) ----------------
t0 = time.time()
config = TemplateMinerConfig(); config.profiling_enabled = False; config.drain_sim_th = 0.4
miner = TemplateMiner(config=config)
BLOCK_ID_PATTERN = re.compile(r'(blk_-?\d+)')
block_ids, tids = [], array('i')
no_block = 0
with open(log_path, 'r', errors='ignore') as f:
    for i, line in enumerate(f):
        line = line.strip()
        m = BLOCK_ID_PATTERN.search(line)
        if m is None: no_block += 1
        block_ids.append(m.group(1) if m else None)
        tids.append(miner.add_log_message(line)["cluster_id"])
        if (i + 1) % 2_000_000 == 0:
            print(f"  parsed {i+1:,} lines ({(time.time()-t0)/60:.1f} min)")
n_lines = len(tids)
print(f"STEP 2: parsed {n_lines:,} lines in {(time.time()-t0)/60:.1f} min, lines without BlockId: {no_block}")

# ---------------- GATE A: template dictionary must match the surviving file exactly ----------------
new_dict = pd.DataFrame([(c.cluster_id, c.get_template()) for c in miner.drain.clusters],
                        columns=['template_id', 'template_str']).sort_values('template_id').reset_index(drop=True)
old_dict = pd.read_csv(os.path.join(PROCESSED_DIR, 'template_dict_th0.4.csv'))
dict_match = (len(new_dict) == len(old_dict) and
              (new_dict['template_id'].values == old_dict['template_id'].values).all() and
              (new_dict['template_str'].values == old_dict['template_str'].values).all())
print(f"GATE A: templates new={len(new_dict)} old={len(old_dict)} -> identical: {dict_match}")

# ---------------- STEP 3: sessions + labels + chronological 70/15/15 split ----------------
t0 = time.time()
parsed_df = pd.DataFrame({'line_idx': np.arange(n_lines), 'block_id': block_ids,
                          'template_id': np.frombuffer(tids, dtype=np.int32).astype(np.int64)})
del block_ids, tids; gc.collect()
labels_df = pd.read_csv(label_path); labels_df.columns = ['block_id', 'label']
valid = set(parsed_df['block_id'].unique()) & set(labels_df['block_id'].unique())
parsed_df = parsed_df[parsed_df['block_id'].isin(valid)].sort_values('line_idx')
sess = parsed_df.groupby('block_id').agg(
    template_seq=('template_id', list), session_start_idx=('line_idx', 'min'),
    session_end_idx=('line_idx', 'max'), session_length=('template_id', 'count')).reset_index()
del parsed_df; gc.collect()
sess = sess.merge(labels_df, on='block_id', how='left')
sess['label_binary'] = (sess['label'] == 'Anomaly').astype(int)
sess = sess.sort_values('session_start_idx').reset_index(drop=True)
n = len(sess); n_tr = int(n * 0.70); n_va = int(n * 0.15)
splits = {'train': sess.iloc[:n_tr].copy(), 'val': sess.iloc[n_tr:n_tr+n_va].copy(), 'test': sess.iloc[n_tr+n_va:].copy()}
print(f"STEP 3: sessions built in {time.time()-t0:.0f}s")

# ---------------- STEP 4: representations (ordered, shuffled, truncated freq) ----------------
NUM_TEMPLATES, MAX_SEQ_LEN, SHUFFLE_SEED = int(new_dict['template_id'].max()), 100, 2026
master_permutation = np.random.RandomState(SHUFFLE_SEED).permutation(300)
reps = {}
for name, df in splits.items():
    k = len(df)
    ordered = np.zeros((k, MAX_SEQ_LEN), dtype=np.int64); shuffled = np.zeros((k, MAX_SEQ_LEN), dtype=np.int64)
    lengths = np.zeros(k, dtype=np.int64); freq = np.zeros((k, NUM_TEMPLATES), dtype=np.float32)
    for i, seq in enumerate(df['template_seq'].values):
        t = np.asarray(seq[:MAX_SEQ_LEN], dtype=np.int64); L = len(t)
        ordered[i, :L] = t
        shuffled[i, :L] = t[master_permutation[master_permutation < L]]
        lengths[i] = L
        np.add.at(freq[i], t - 1, 1)
    reps[name] = {'ordered': ordered, 'shuffled': shuffled, 'seq_lengths': lengths, 'freq': freq,
                  'labels': df['label_binary'].values, 'block_id': df['block_id'].values}

# ---------------- GATE B: every count/sequence must match the conference-phase output ----------------
EXP_ORD0 = [1,2,1,1,3,3,4,4,3,4,5,5,5,6,1,7,6,1,8,8,5,5,9,10,6,6,1,1,7,11,5,5,1,6,1,7,9,9,9,9,9,9,9,9,9,9,11,10,
            6,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,5,5,9,9,9,9,9,9] + [9]*28
EXP_SHUF0 = [4,10,9,9,4,9,6,3,9,8,9,9,9,9,9,11,9,9,9,9,5,3,9,5,2,9,1,9,9,9,9,9,1,9,9,9,7,5,9,9,4,5,9,5,9,9,9,9,
             9,9,6,9,9,5,5,9,9,6,9,1,1,9,9,9,9,9,7,3,9,9,6,6,5,9,9,9,1,8,9,9,9,9,5,9,1,9,9,9,9,9,9,1,10,1,6,9,1,7,11,9]
checks = {
    'raw lines == 11,175,629': n_lines == 11_175_629,
    'lines without BlockId == 0': no_block == 0,
    'templates == 45 and identical to saved dict': dict_match and NUM_TEMPLATES == 45,
    'sessions == 575,061': n == 575_061,
    'anomalies == 16,838': int(sess['label_binary'].sum()) == 16_838,
    'split sizes 402,542/86,259/86,260': (len(splits['train']), len(splits['val']), len(splits['test'])) == (402_542, 86_259, 86_260),
    'train labels 389,427/13,115': splits['train']['label_binary'].value_counts().to_dict() == {0: 389_427, 1: 13_115},
    'val labels 83,652/2,607': splits['val']['label_binary'].value_counts().to_dict() == {0: 83_652, 1: 2_607},
    'test labels 85,144/1,116': splits['test']['label_binary'].value_counts().to_dict() == {0: 85_144, 1: 1_116},
    'train session 0 ordered == conference': reps['train']['ordered'][0].tolist() == EXP_ORD0,
    'train session 0 shuffled == conference': reps['train']['shuffled'][0].tolist() == EXP_SHUF0,
    'truncated sessions 36/4/4': tuple(int((d['session_length'] > 100).sum()) for d in splits.values()) == (36, 4, 4),
    'freq sums == seq lengths (all splits)': all((reps[s]['freq'].sum(1) == reps[s]['seq_lengths']).all() for s in reps),
}
print("\nGATE B:")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
all_pass = all(checks.values())

# ---------------- STEP 5: save only if everything passed ----------------
if all_pass:
    t0 = time.time()
    sess.to_pickle(os.path.join(PROCESSED_DIR, 'sessions_full.pkl'))
    for name, df in splits.items():
        df.to_pickle(os.path.join(PROCESSED_DIR, f'sessions_{name}.pkl'))
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'wb') as f:
        pickle.dump({'representations': reps, 'num_templates': NUM_TEMPLATES, 'max_seq_len': MAX_SEQ_LEN,
                     'shuffle_seed': SHUFFLE_SEED, 'master_permutation': master_permutation}, f, protocol=4)
    print(f"\nALL GATES PASSED -- saved sessions_full/train/val/test.pkl + representations.pkl in {time.time()-t0:.0f}s")
    print("  ->", PROCESSED_DIR)
else:
    print("\nSTOP: at least one gate FAILED -- nothing was saved. Paste this output back.")
