# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 28 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 14 (final) — Export: results package and prediction package (CPU runtime; no GPU needed). Last Colab cell.
#   Re-run after Cells 15 / 15B / 15C / 16: picks up their result files and score files automatically, adds the frozen
#   MiniLM template embeddings (to the prediction zip, with EMBEDDINGS.json in the results zip), and exports the BGL
#   collapsed-to-dense template-ID mapping correctly (the first export wrote the pickle's top-level keys instead).
#   LogOrder_results.zip     (flat, no folders): every result CSV/JSON of Cells 1-16, the Drain3 template
#                            dictionaries, the exact split of every session/window (HDFS block ids; BGL and
#                            Thunderbird window start lines, main and alternative splits), environment versions,
#                            and MANIFEST.csv (size, rows, SHA-256 of every file).
#   LogOrder_predictions.zip the saved per-run validation/test scores (.npz) that Cell 13 re-checked, plus the template
#                            embeddings of Cell 15; needed only to re-run the bootstrap or Cells 15-16.
#   No model weights, no raw logs, no paper material in either zip.
#   Both are written to For Journal/export/ on Drive.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, glob, json, pickle, hashlib, zipfile, shutil, sys, platform, time
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird')
SENS_DIR = os.path.join(ROOT, 'For Journal', 'data', 'sensitivity')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
EXP_DIR = os.path.join(ROOT, 'For Journal', 'export'); os.makedirs(EXP_DIR, exist_ok=True)
STAGE = '/content/logorder_export'
shutil.rmtree(STAGE, ignore_errors=True); os.makedirs(STAGE)
t0 = time.time()

# ---------------- 1. result files (top level of revision_R2 only; CSV and JSON only) ----------------
res = sorted(f for f in os.listdir(REV_DIR) if f.startswith('R2_') and f.endswith(('.csv', '.json')))
for f in res: shutil.copy2(os.path.join(REV_DIR, f), os.path.join(STAGE, f))
print(f"result files copied: {len(res)}")

# ---------------- 2. Drain3 template dictionaries and Thunderbird metadata ----------------
extra = [(PROCESSED_DIR, 'template_dict_th0.4.csv', 'HDFS_template_dict_th0.4.csv'),
         (PROCESSED_DIR, 'bgl_template_dict_th0.4.csv', 'BGL_template_dict_th0.4.csv'),
         (PROCESSED_DIR, 'bgl_template_dict_collapsed_th0.4.csv', 'BGL_template_dict_collapsed_th0.4.csv'),
         (TB_DIR, 'tb_template_dict_th0.4.csv', 'TB_template_dict_th0.4.csv'),
         (TB_DIR, 'tb_meta.json', 'TB_meta.json'), (TB_DIR, 'tb_parse_audit.csv', 'TB_parse_audit.csv')]
for d, f, new in extra:
    p = os.path.join(d, f)
    if os.path.exists(p): shutil.copy2(p, os.path.join(STAGE, new))
    else: print("  missing (skipped):", p)
remap = os.path.join(PROCESSED_DIR, 'bgl_id_remapping.pkl')
if os.path.exists(remap):
    with open(remap, 'rb') as f: rm = pickle.load(f)
    o2n = rm['old_to_new'] if isinstance(rm, dict) and 'old_to_new' in rm else None
    if o2n is not None:
        mp = pd.DataFrame(sorted((int(a), int(b)) for a, b in o2n.items()), columns=['collapsed_template_id', 'dense_id'])
        mp.to_csv(os.path.join(STAGE, 'BGL_id_remapping.csv'), index=False)
        ok = (len(mp) == 527 and sorted(mp.dense_id) == list(range(1, 528)) and mp.collapsed_template_id.is_unique
              and int(rm.get('new_vocab_size', 527)) == 527)
        print(f"  GATE BGL id mapping: {len(mp)} rows, dense ids 1..527 each once: {'PASS' if ok else 'FAIL'}")
        if not ok: raise SystemExit("STOP: BGL id mapping is not the expected 527 -> dense map -- paste output back.")
    else:
        raise SystemExit("STOP: bgl_id_remapping.pkl has no 'old_to_new' mapping -- paste output back.")

# ---------------- 3. exact splits ----------------
with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
    R = pickle.load(f)['representations']
h = pd.concat([pd.DataFrame({'block_id': np.asarray(R[s]['block_id']), 'label': np.asarray(R[s]['labels']).astype(int),
                             'length_truncated_100': R[s]['seq_lengths'], 'split_chronological': s})
               for s in ['train', 'val', 'test']], ignore_index=True)
del R
n = len(h); p = np.random.RandomState(2026).permutation(n); n_tr, n_va = int(n * 0.70), int(n * 0.15)
rs = np.empty(n, dtype=object); rs[p[:n_tr]] = 'train'; rs[p[n_tr:n_tr + n_va]] = 'val'; rs[p[n_tr + n_va:]] = 'test'
h['split_random_cell12'] = rs
h.to_csv(os.path.join(STAGE, 'HDFS_splits.csv'), index=False)
bg = pd.concat([pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')).assign(split_chronological=s)
                for s in ['train', 'val', 'test']], ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
bg['chunk'] = pd.cut(bg.index, bins=10, labels=False)
bg['split_chunk_rule'] = bg['chunk'].map(lambda c: 'val' if c == 1 else ('test' if c in (7, 8) else 'train'))
bg['window_length'] = bg['template_seq'].map(len)
bg[['start_line_idx', 'window_length', 'label_binary', 'chunk', 'split_chunk_rule', 'split_chronological']].to_csv(
    os.path.join(STAGE, 'BGL_splits.csv'), index=False)
tb = pd.read_pickle(os.path.join(TB_DIR, 'tb_windows_full.pkl')).sort_values('start_line_idx').reset_index(drop=True)
k = len(tb); a, b = int(k * 0.70), int(k * 0.85)
tb['split_chunk_rule'] = tb['chunk'].map(lambda c: 'val' if c == 1 else ('test' if c in (7, 8) else 'train'))
tb['split_chronological_cell12'] = np.where(tb.index < a, 'train', np.where(tb.index < b, 'val', 'test'))
tb[['start_line_idx', 'window_length', 'label_binary', 'chunk', 'split_chunk_rule', 'split_chronological_cell12']].to_csv(
    os.path.join(STAGE, 'TB_splits.csv'), index=False)
# gates: split sizes must equal what the experiments used
g = {'HDFS chronological': tuple(h.split_chronological.value_counts()[['train', 'val', 'test']]) == (402542, 86259, 86260),
     'HDFS random': tuple(h.split_random_cell12.value_counts()[['train', 'val', 'test']]) == (402542, 86259, 86260),
     'BGL chunk rule': tuple(bg.split_chunk_rule.value_counts()[['train', 'val', 'test']]) == (33236, 4748, 9496),
     'BGL chronological': tuple(bg.split_chronological.value_counts()[['train', 'val', 'test']]) == (33236, 7122, 7122),
     'TB chunk rule': tuple(tb.split_chunk_rule.value_counts()[['train', 'val', 'test']]) == (70000, 10000, 20000),
     'TB chronological': tuple(tb.split_chronological_cell12.value_counts()[['train', 'val', 'test']]) == (70000, 15000, 15000)}
for name, ok in g.items(): print(f"  GATE split sizes {name:20s}: {'PASS' if ok else 'FAIL'}")
if not all(g.values()): raise SystemExit("STOP: exported splits differ from the experiments -- paste output back.")

# ---------------- 4. environment ----------------
pk = {}
for m in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'drain3', 'sentence-transformers']:
    try: pk[m] = version(m)
    except PackageNotFoundError: pk[m] = 'not installed in this export session'
env = dict(export_time=time.strftime('%Y-%m-%d %H:%M:%S'), python=sys.version.split()[0], platform=platform.platform(),
           packages_in_export_session=pk,
           note=('Training ran on Colab GPUs: NVIDIA L4 for Cells 3-8B, Tesla T4 for Cells 9-16 (see R2_09_gpu.json and '
                 'the per-cell headers). Cells 15-16 used sentence-transformers 5.7.0 with torch 2.14.1 on a Tesla T4. '
                 'Library versions printed by each cell are in the notebook outputs.'))
json.dump(env, open(os.path.join(STAGE, 'ENVIRONMENT.json'), 'w'), indent=1)

# ---------------- 4b. template embeddings of Cells 15-16 (arrays go to the prediction zip) ----------------
EMB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'embeddings')
emb_files, emb_info = [], {}
for ds in ['HDFS', 'BGL', 'TB']:
    p = os.path.join(EMB_DIR, f'{ds}_MiniLM_L6_v2.npz')
    if not os.path.exists(p):
        raise SystemExit(f"STOP: {p} missing -- Cell 15 saves it; paste output back.")
    z = np.load(p, allow_pickle=False)
    emb_info[ds] = dict(file=f'EMB_{ds}_MiniLM_L6_v2.npz', model=str(z['model']), shape=list(z['E'].shape),
                        row0='zeros (padding)', template_strings_sha256=str(z['strings_sha256']))
    emb_files.append((p, emb_info[ds]['file']))
json.dump(emb_info, open(os.path.join(STAGE, 'EMBEDDINGS.json'), 'w'), indent=1)
need = ['R2_15_semantic_results.csv', 'R2_15_semantic_tests.csv', 'R2_15_semantic_summary.csv', 'R2_15_auprc_tests.csv',
        'R2_15b_tb_long_results.csv', 'R2_15b_tb_long_epoch_log.csv', 'R2_15b_tb_long_tests.csv', 'R2_15b_tb_long_summary.csv',
        'R2_15c_hdfs_long_results.csv', 'R2_15c_hdfs_long_epoch_log.csv', 'R2_15c_hdfs_long_tests.csv', 'R2_15c_hdfs_long_summary.csv',
        'R2_16_bgl_long_results.csv', 'R2_16_bgl_long_epoch_log.csv', 'R2_16_bgl_long_tests.csv', 'R2_16_bgl_long_summary.csv']
miss = [f for f in need if f not in res]
print(f"  GATE Cell 15 / 15B / 15C / 16 result files present ({len(need)}): {'PASS' if not miss else 'FAIL ' + str(miss)}")
if miss: raise SystemExit("STOP: Cell 15 result files missing -- paste output back.")

# ---------------- 5. manifest ----------------
def sha(path):
    hsh = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): hsh.update(chunk)
    return hsh.hexdigest()
man = []
for f in sorted(os.listdir(STAGE)):
    pth = os.path.join(STAGE, f)
    rows = sum(1 for _ in open(pth, encoding='utf-8', errors='ignore')) - 1 if f.endswith('.csv') else np.nan
    man.append(dict(file=f, bytes=os.path.getsize(pth), rows=rows, sha256=sha(pth)))
pd.DataFrame(man).to_csv(os.path.join(STAGE, 'MANIFEST.csv'), index=False)
bad = [f for f in os.listdir(STAGE) if not f.endswith(('.csv', '.json'))]
print(f"  GATE only CSV/JSON files, no sub-folders, no paper material: {'PASS' if not bad and all(os.path.isfile(os.path.join(STAGE, f)) for f in os.listdir(STAGE)) else 'FAIL ' + str(bad)}")

# ---------------- 6. zips ----------------
rz = os.path.join(EXP_DIR, 'LogOrder_results.zip')
with zipfile.ZipFile(rz + '.tmp', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(STAGE)): z.write(os.path.join(STAGE, f), arcname=f)
os.replace(rz + '.tmp', rz)
preds = sorted(glob.glob(os.path.join(REV_DIR, 'neural_preds', '*.npz')) + glob.glob(os.path.join(REV_DIR, 'preds', '*.npz')))
pz = os.path.join(EXP_DIR, 'LogOrder_predictions.zip')
with zipfile.ZipFile(pz + '.tmp', 'w', zipfile.ZIP_STORED) as z:
    for f in preds: z.write(f, arcname=os.path.basename(f))
    for f, arc in emb_files: z.write(f, arcname=arc)
os.replace(pz + '.tmp', pz)
with zipfile.ZipFile(pz) as z: n_in = len(z.namelist()); dups = n_in - len(set(z.namelist()))
print(f"\nLogOrder_results.zip    : {len(man) + 1} files, {os.path.getsize(rz) / 1e6:.1f} MB")
print(f"LogOrder_predictions.zip: {n_in} files ({n_in - len(emb_files)} score files + {len(emb_files)} embedding files), "
      f"{os.path.getsize(pz) / 1e6:.1f} MB, duplicate names {dups}")
print(pd.DataFrame(man)[['file', 'bytes', 'rows']].to_string(index=False))
print(f"\nSaved in {EXP_DIR} | total time {(time.time() - t0) / 60:.1f} min")
