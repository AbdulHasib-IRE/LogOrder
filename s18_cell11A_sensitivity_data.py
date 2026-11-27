# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 18 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 11A — Sensitivity data: Drain3 threshold and BGL window size (no GPU needed).
#   Re-parses the raw HDFS and BGL logs with the exact Cell 0A / 0B pipelines, changing ONE
#   setting at a time (main study: sim_th 0.4, BGL windows of 100 lines):
#     HDFS : sim_th 0.3 and 0.5                     (sessions and 70/15/15 split unchanged)
#     BGL  : sim_th 0.3 and 0.5 with 100-line windows; sim_th 0.4 with 20-, 50- and 200-line windows
#   BGL keeps the regex dump-fragment collapse of Cell 0B, the dense id remap over all windows,
#   and the 10-chunk split (train 0,2,3,4,5,6,9 | val 1 | test 7,8) used since Cell 3.
#   Gates: HDFS session lengths/labels must equal the main representations (sessions do not depend
#   on the parser); BGL rebuilt at sim_th 0.4 with 100-line windows must equal the saved main windows.
#   Output: For Journal/data/sensitivity/*.npz. Restart-safe (finished variants are skipped).
# ================================================================================
# [Colab shell line, kept as a comment; install packages from requirements.txt] !pip install -q drain3

from google.colab import drive
drive.mount('/content/drive')

import os, re, gc, time, json, pickle, tarfile, urllib.request
from array import array
import numpy as np
import pandas as pd
from importlib.metadata import version
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
SENS_DIR = os.path.join(ROOT, 'For Journal', 'data', 'sensitivity'); os.makedirs(SENS_DIR, exist_ok=True)
LOCAL = '/content/sens_raw'; os.makedirs(LOCAL, exist_ok=True)
ZENODO = 'https://zenodo.org/record/3227177/files/'
print("drain3 version:", version("drain3"), "| numpy", np.__version__, "| pandas", pd.__version__)

def miner_for(th):
    cfg = TemplateMinerConfig(); cfg.profiling_enabled = False; cfg.drain_sim_th = th
    return TemplateMiner(config=cfg)

def fetch(name):
    path = os.path.join(LOCAL, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(ZENODO + name, path)           # same plain request as Cells 0A/0B
    with tarfile.open(path, 'r:gz') as tar:
        tar.extractall(path=LOCAL)

def save_npz(path, **arrs):
    np.savez_compressed(path + '.tmp.npz', **arrs); os.replace(path + '.tmp.npz', path)

# ================================================================================
# HDFS — sim_th 0.3 and 0.5 (Cell 0A pipeline: Drain3 on the whole stripped line)
# ================================================================================
with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
    main = pickle.load(f)['representations']
main_len = {s: main[s]['seq_lengths'] for s in ['train', 'val', 'test']}
main_y = {s: np.asarray(main[s]['labels']).astype(int) for s in ['train', 'val', 'test']}
main_bid = {s: np.asarray(main[s]['block_id']) for s in ['train', 'val', 'test']}
del main; gc.collect()
BLOCK_ID_PATTERN = re.compile(r'(blk_-?\d+)')
hdfs_ready = False
for th in [0.3, 0.5]:
    out = os.path.join(SENS_DIR, f'HDFS_th{th}.npz')
    if os.path.exists(out):
        print(f"HDFS sim_th {th}: skipped, already saved"); continue
    if not hdfs_ready:
        t0 = time.time(); fetch('HDFS_1.tar.gz'); hdfs_ready = True
        print(f"HDFS archive ready ({time.time()-t0:.0f}s)")
    t0 = time.time(); miner = miner_for(th)
    block_ids, tids = [], array('i')
    with open(os.path.join(LOCAL, 'HDFS.log'), 'r', errors='ignore') as f:
        for i, line in enumerate(f):
            line = line.strip()
            m = BLOCK_ID_PATTERN.search(line)
            block_ids.append(m.group(1) if m else None)
            tids.append(miner.add_log_message(line)['cluster_id'])
    V = len(miner.drain.clusters); n_lines = len(tids)
    parsed = pd.DataFrame({'line_idx': np.arange(n_lines), 'block_id': block_ids,
                           'template_id': np.frombuffer(tids, dtype=np.int32).astype(np.int64)})
    del block_ids, tids, miner; gc.collect()
    labels_df = pd.read_csv(os.path.join(LOCAL, 'anomaly_label.csv')); labels_df.columns = ['block_id', 'label']
    valid = set(parsed['block_id'].unique()) & set(labels_df['block_id'].unique())
    parsed = parsed[parsed['block_id'].isin(valid)].sort_values('line_idx')
    sess = parsed.groupby('block_id').agg(template_seq=('template_id', list), session_start_idx=('line_idx', 'min')).reset_index()
    del parsed; gc.collect()
    sess = sess.merge(labels_df, on='block_id', how='left')
    sess['label_binary'] = (sess['label'] == 'Anomaly').astype(int)
    sess = sess.sort_values('session_start_idx').reset_index(drop=True)
    n = len(sess); n_tr = int(n * 0.70); n_va = int(n * 0.15)
    parts = {'train': sess.iloc[:n_tr], 'val': sess.iloc[n_tr:n_tr + n_va], 'test': sess.iloc[n_tr + n_va:]}
    arrs, ok = {'V': V}, True
    for s, df in parts.items():
        k = len(df); X = np.zeros((k, 100), dtype=np.int16); L = np.zeros(k, dtype=np.int64)
        for i, q in enumerate(df['template_seq'].values):
            t = np.asarray(q[:100], dtype=np.int64); X[i, :len(t)] = t; L[i] = len(t)
        y = df['label_binary'].values.astype(int)
        ok &= np.array_equal(L, main_len[s]) and np.array_equal(y, main_y[s]) and np.array_equal(df['block_id'].values, main_bid[s])
        arrs.update({f'X_{s}': X, f'L_{s}': L, f'y_{s}': y})
    print(f"HDFS sim_th {th}: {n_lines:,} lines, {V} templates, {n:,} sessions, {(time.time()-t0)/60:.1f} min | "
          f"GATE sessions, lengths, labels, block order identical to the main study: {'PASS' if ok else 'FAIL'}")
    if not ok: raise SystemExit("STOP: HDFS sessions differ from the main study -- paste output back.")
    save_npz(out, **arrs); del sess, parts, arrs; gc.collect()

# ================================================================================
# BGL — Cell 0B pipeline (Content field, dump-fragment collapse, dense remap), chunk split
# ================================================================================
def parse_bgl_line(line):
    parts = line.rstrip("\n").split(" ", 8)
    if len(parts) < 9:
        return None
    label, rest = parts[0], parts[8]
    rest_parts = rest.split(" ", 1)
    return label, (rest_parts[1] if len(rest_parts) > 1 else "")

def looks_like_dump_fragment(template_str):
    s = str(template_str)
    if re.search(r'\b(r\d{2}=|fpr\d*=|lr[:=]|cr[:=]|xer[:=]|ctr[:=]|msr[:=]|dear[:=]|esr[:=])', s):
        return True
    tokens = s.split()
    hex_like = sum(1 for t in tokens if re.match(r'^\d{1,2}:[0-9a-fA-F]{6,8}$', t) or re.match(r'^0x[0-9a-fA-F]+$', t))
    return len(tokens) > 0 and hex_like / len(tokens) > 0.5

def bgl_lines(th):
    """Line-level collapsed template ids, labels and original line index at threshold th (Cell 0B steps 2-3)."""
    miner = miner_for(th); tids, labs, lidx = array('i'), array('b'), array('i')
    with open(os.path.join(LOCAL, 'BGL.log'), 'r', errors='ignore') as f:
        for i, line in enumerate(f):
            p = parse_bgl_line(line)
            if p is None: continue
            tids.append(miner.add_log_message(p[1])['cluster_id']); labs.append(0 if p[0] == '-' else 1); lidx.append(i)
    d = pd.DataFrame([(c.cluster_id, c.get_template()) for c in miner.drain.clusters], columns=['template_id', 'template_str'])
    d['template_str'] = d['template_str'].replace('', np.nan).fillna('<EMPTY_LINE>').astype(str)
    dump_ids = set(d.loc[d['template_str'].apply(looks_like_dump_fragment), 'template_id'])
    generic = int(d['template_id'].max()) + 1
    t = np.frombuffer(tids, dtype=np.int32).astype(np.int64)
    t = np.where(np.isin(t, list(dump_ids)), generic, t)
    return t, np.frombuffer(labs, dtype=np.int8).astype(np.int64), np.frombuffer(lidx, dtype=np.int32).astype(np.int64), len(d), len(dump_ids)

def bgl_windows(t, lab, lidx, W):
    """W-line windows (last one dropped if shorter than W/2), anomalous if any line is (Cell 0B step 4),
    dense id remap over all windows (Cell 0B step 5), 10 chronological chunks -> train/val/test."""
    recs = []
    for start in range(0, len(t), W):
        end = min(start + W, len(t))
        if end - start < W // 2: continue
        recs.append((t[start:end], int(lab[start:end].max()), int(lidx[start])))
    ids = np.unique(np.concatenate([r[0] for r in recs]))
    remap = {old: new for new, old in enumerate(ids, start=1)}
    n = len(recs); X = np.zeros((n, W), dtype=np.int16); L = np.zeros(n, dtype=np.int64)
    y = np.array([r[1] for r in recs]); start_idx = np.array([r[2] for r in recs])
    for i, r in enumerate(recs):
        X[i, :len(r[0])] = [remap[v] for v in r[0]]; L[i] = len(r[0])
    chunk = pd.cut(np.arange(n), bins=10, labels=False)
    split = np.where(np.isin(chunk, (0, 2, 3, 4, 5, 6, 9)), 'train', np.where(chunk == 1, 'val', 'test'))
    return X, L, y, start_idx, split, len(ids)

VARIANTS = [(0.4, 100, 'GATE'), (0.3, 100, 'th'), (0.5, 100, 'th'), (0.4, 20, 'W'), (0.4, 50, 'W'), (0.4, 200, 'W')]
todo = [v for v in VARIANTS if v[2] != 'GATE' and not os.path.exists(os.path.join(SENS_DIR, f'BGL_th{v[0]}_W{v[1]}.npz'))]
if not todo:
    print("BGL: all variants already saved")
else:
    t0 = time.time(); fetch('BGL.tar.gz'); print(f"BGL archive ready ({time.time()-t0:.0f}s)")
    lines = {}
    for th in sorted({0.4} | {v[0] for v in todo}):
        t0 = time.time(); lines[th] = bgl_lines(th)
        print(f"BGL sim_th {th}: {len(lines[th][0]):,} lines, {lines[th][3]} raw templates, {lines[th][4]} collapsed as dump "
              f"fragments, {(time.time()-t0)/60:.1f} min")
    # gate: sim_th 0.4 + 100-line windows must reproduce the saved main BGL windows
    X, L, y, st, split, Vb = bgl_windows(*lines[0.4][:3], 100)
    saved = pd.concat([pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']],
                      ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
    same = (len(saved) == len(y) and np.array_equal(saved['label_binary'].values, y) and
            np.array_equal(saved['start_line_idx'].values, st) and
            all(list(a) == list(X[i, :L[i]]) for i, a in enumerate(saved['template_seq'].values)))
    print(f"GATE BGL rebuilt at sim_th 0.4 / 100-line windows identical to the saved main windows "
          f"({len(y):,} windows, V={Vb}): {'PASS' if same else 'FAIL'}")
    if not same: raise SystemExit("STOP: BGL rebuild does not match the main study -- paste output back.")
    for th, W, _ in todo:
        X, L, y, st, split, Vb = bgl_windows(*lines[th][:3], W)
        arrs = {'V': Vb}
        for s in ['train', 'val', 'test']:
            m = split == s; arrs.update({f'X_{s}': X[m], f'L_{s}': L[m], f'y_{s}': y[m]})
        save_npz(os.path.join(SENS_DIR, f'BGL_th{th}_W{W}.npz'), **arrs)
        print(f"  saved BGL sim_th {th}, {W}-line windows: V={Vb}, windows (train/val/test) = "
              f"{[(int((split == s).sum()), int(y[split == s].sum())) for s in ['train', 'val', 'test']]}  (windows, anomalous)")

print("\nSensitivity files:", sorted(os.listdir(SENS_DIR)))
