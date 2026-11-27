# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 14 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 8A (v2) — THUNDERBIRD, third dataset (CPU runtime is enough; no GPU needed).
#   v2: the download no longer sends a browser User-Agent (Zenodo answered 403); it uses the
#       plain Python request that worked for HDFS and BGL in Cells 0A/0B, and tries two Zenodo URLs.
#   Source : the same Loghub Zenodo record used for HDFS and BGL
#            (v7, DOI 10.5281/zenodo.3227177), file Thunderbird.tar.gz.
#   Scope  : the first 10,000,000 lines, streamed (the 2.0 GB archive is not downloaded in full).
#   Parsing: the BGL pipeline from Cell 0B unchanged -- Drain3, sim_th 0.4, Content field
#            (the text after the component token); label = first token, '-' normal, else alert.
#            The BGL-only "dump fragment" collapse is NOT applied (it was specific to BGL).
#   Windows: 100-line fixed windows, window anomalous if any line is (BGL rule); the last
#            window is dropped if it has < 50 lines (BGL rule).
#   Split  : the BGL block-chunk rule, fixed before seeing Thunderbird: 10 chronological chunks,
#            train = chunks 0,2,3,4,5,6,9 | val = chunk 1 | test = chunks 7,8.
#   Restart-safe: every stage is saved to Drive and skipped when it already exists.
# ================================================================================
# [Colab shell line, kept as a comment; install packages from requirements.txt] !pip install -q drain3

from google.colab import drive
drive.mount('/content/drive')

import os, io, gzip, json, time, shutil, hashlib, tarfile, urllib.request
from array import array
from collections import Counter
import numpy as np
import pandas as pd
from importlib.metadata import version
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird'); os.makedirs(TB_DIR, exist_ok=True)
URLS = ['https://zenodo.org/record/3227177/files/Thunderbird.tar.gz',          # URL form used in Cells 0A/0B
        'https://zenodo.org/records/3227177/files/Thunderbird.tar.gz?download=1']
N_LINES = 10_000_000
RAW_GZ = os.path.join(TB_DIR, 'thunderbird_first10M.log.gz')
PARSED = os.path.join(TB_DIR, 'tb_parsed.npz')
DICT_CSV = os.path.join(TB_DIR, 'tb_template_dict_th0.4.csv')
FULL_PKL = os.path.join(TB_DIR, 'tb_windows_full.pkl')
META = os.path.join(TB_DIR, 'tb_meta.json')
LOCAL_GZ = '/content/thunderbird_first10M.log.gz'
TRAIN_CH, VAL_CH, TEST_CH = (0, 2, 3, 4, 5, 6, 9), (1,), (7, 8)
meta = json.load(open(META)) if os.path.exists(META) else {}
def save_meta():
    tmp = META + '.tmp'; json.dump(meta, open(tmp, 'w'), indent=1); os.replace(tmp, META)
print("drain3 version:", version("drain3"), "| numpy", np.__version__, "| pandas", pd.__version__)
meta['drain3_version'] = version('drain3')

# ---------------- STAGE 1: stream the first N lines ----------------
t0 = time.time()
if os.path.exists(RAW_GZ):
    print(f"STAGE 1: skipped, {RAW_GZ} already on Drive ({os.path.getsize(RAW_GZ)/1e6:.0f} MB)")
else:
    resp, URL = None, None
    for u in URLS:                                    # same plain urllib request as Cells 0A/0B (no custom headers)
        try:
            resp = urllib.request.urlopen(u, timeout=120); URL = u; break
        except Exception as ex:
            print(f"  could not open {u}: {ex}")
    if resp is None: raise SystemExit("STOP: Zenodo refused every URL -- paste output back.")
    print(f"  streaming from {URL}")
    h = hashlib.sha256(); n = 0; member_name = None
    with resp:
        tar = tarfile.open(fileobj=resp, mode='r|gz')
        for m in tar:
            if m.isfile() and m.name.lower().endswith('.log'):
                member_name = m.name; f = tar.extractfile(m); break
        assert member_name is not None, "no .log member found in the archive"
        with gzip.open(LOCAL_GZ, 'wb', compresslevel=4) as out:
            for raw in f:
                out.write(raw); h.update(raw); n += 1
                if n % 2_000_000 == 0: print(f"  streamed {n:,} lines ({time.time()-t0:.0f}s)")
                if n >= N_LINES: break
    shutil.copy(LOCAL_GZ, RAW_GZ + '.part'); os.replace(RAW_GZ + '.part', RAW_GZ)
    meta.update(source_url=URL, archive_member=member_name, lines_streamed=n, sha256_first_lines=h.hexdigest())
    save_meta()
    print(f"STAGE 1: member '{member_name}', {n:,} lines streamed, sha256 {h.hexdigest()[:16]}..., "
          f"{os.path.getsize(RAW_GZ)/1e6:.0f} MB gz on Drive, {time.time()-t0:.0f}s")

# ---------------- STAGE 2: Drain3 on the Content field (BGL Cell 0B logic) ----------------
def parse_line(line):
    parts = line.rstrip('\n').split(None, 8)          # whitespace split (tolerates padded day fields)
    if len(parts) < 9:
        return None
    rest = parts[8]
    rp = rest.split(' ', 1)                           # drop the component token, keep the message
    return parts[0], (rp[1] if len(rp) > 1 else ''), rp[0]

t0 = time.time()
if os.path.exists(PARSED) and os.path.exists(DICT_CSV):
    z = np.load(PARSED); labels, tids, line_idx = z['labels'], z['tids'], z['line_idx']
    print(f"STAGE 2: skipped, parsed arrays on Drive ({len(tids):,} lines)")
else:
    src = LOCAL_GZ if os.path.exists(LOCAL_GZ) else RAW_GZ
    config = TemplateMinerConfig(); config.profiling_enabled = False; config.drain_sim_th = 0.4
    miner = TemplateMiner(config=config)
    lab, tid, lidx = array('b'), array('i'), array('i')
    failed = 0; comp_colon = 0; label_tokens = Counter(); examples = []
    with gzip.open(src, 'rt', errors='ignore') as f:
        for i, line in enumerate(f):
            p = parse_line(line)
            if p is None:
                failed += 1; continue
            label_tokens[p[0]] += 1
            comp_colon += p[2].endswith(':')
            tid.append(miner.add_log_message(p[1])['cluster_id'])
            lab.append(0 if p[0] == '-' else 1); lidx.append(i)
            if len(examples) < 5 and i % 997 == 0: examples.append((p[0], p[2], p[1][:90]))
            if (i + 1) % 1_000_000 == 0:
                print(f"  parsed {i+1:,} lines, templates so far {len(miner.drain.clusters):,} ({(time.time()-t0)/60:.1f} min)")
    labels = np.frombuffer(lab, dtype=np.int8).astype(np.int8)
    tids = np.frombuffer(tid, dtype=np.int32).astype(np.int32)
    line_idx = np.frombuffer(lidx, dtype=np.int32).astype(np.int32)
    tdict = pd.DataFrame([(c.cluster_id, c.size, c.get_template()) for c in miner.drain.clusters],
                         columns=['template_id', 'count', 'template_str']).sort_values('template_id')
    tdict.to_csv(DICT_CSV, index=False)
    np.savez_compressed(PARSED, labels=labels, tids=tids, line_idx=line_idx)
    meta.update(parsed_lines=int(len(tids)), failed_lines=int(failed), templates=int(len(tdict)),
                component_token_ends_with_colon=float(comp_colon / max(len(tids), 1)),
                label_tokens_top=dict(label_tokens.most_common(15)))
    save_meta()
    print(f"STAGE 2: parsed {len(tids):,} lines, failed {failed:,}, templates {len(tdict):,}, "
          f"{(time.time()-t0)/60:.1f} min")
    print(f"  component token ends with ':' for {comp_colon / max(len(tids), 1):.4%} of lines")
    print(f"  first-token label values (top 15): {label_tokens.most_common(15)}")
    for e in examples: print(f"  example: label={e[0]!r} component={e[1]!r} content={e[2]!r}")

tdict = pd.read_csv(DICT_CSV)
V = int(tids.max())
g_contig = set(np.unique(tids)) == set(range(1, V + 1)) and len(tdict) == V
g_fail = meta.get('failed_lines', 0) / max(meta.get('lines_streamed', len(tids)), 1) < 0.001
print(f"GATE template ids contiguous 1..{V} and match dictionary: {'PASS' if g_contig else 'FAIL'}")
print(f"GATE unparsed lines < 0.1%: {'PASS' if g_fail else 'FAIL'} ({meta.get('failed_lines', 0):,})")
print(f"  anomalous lines: {int(labels.sum()):,} of {len(labels):,} ({labels.mean():.4%})")
if not (g_contig and g_fail): raise SystemExit("STOP: parsing gate failed -- paste output back.")

# ---------------- STAGE 3: 100-line windows + BGL chunk split ----------------
recs = []
n = len(tids)
for start in range(0, n, 100):
    end = min(start + 100, n)
    if end - start < 50:
        continue
    recs.append({'window_idx': start // 100, 'template_seq': tids[start:end].astype(np.int64).tolist(),
                 'label_binary': int(labels[start:end].max()), 'window_length': end - start,
                 'start_line_idx': int(line_idx[start])})
full = pd.DataFrame(recs).sort_values('start_line_idx').reset_index(drop=True)
full['chunk'] = pd.cut(full.index, bins=10, labels=False)
full.to_pickle(FULL_PKL)
split_of = {**{c: 'train' for c in TRAIN_CH}, **{c: 'val' for c in VAL_CH}, **{c: 'test' for c in TEST_CH}}
full['split'] = full['chunk'].map(split_of)
for s in ['train', 'val', 'test']:
    full[full.split == s][['window_idx', 'template_seq', 'label_binary', 'window_length', 'start_line_idx']] \
        .reset_index(drop=True).to_pickle(os.path.join(TB_DIR, f'tb_sessions_{s}.pkl'))
per_chunk = full.groupby('chunk').label_binary.agg(['size', 'sum']).reset_index()
print(f"\nSTAGE 3: windows {len(full):,} (anomalous {int(full.label_binary.sum()):,}, "
      f"{full.label_binary.mean():.4%}); per chunk [windows, anomalous]: "
      f"{per_chunk[['size', 'sum']].values.tolist()}")
counts = {s: (int((full.split == s).sum()), int(full[full.split == s].label_binary.sum())) for s in ['train', 'val', 'test']}
print(f"  split sizes (windows, anomalous): {counts}")
g_split = sum(v[0] for v in counts.values()) == len(full) and all(v[1] > 0 for v in counts.values())
print(f"GATE splits cover every window and each split has anomalous windows: {'PASS' if g_split else 'FAIL'}")

# vocabulary and leakage census (same measures as Cell 1)
tr, te = full[full.split == 'train'], full[full.split == 'test']
tr_vocab = set(t for s in tr.template_seq for t in s)
te_only = set(t for s in te.template_seq for t in s) - tr_vocab
tr_exact = set(tuple(s) for s in tr.template_seq)
tr_multi = set(tuple(sorted(Counter(s).items())) for s in tr.template_seq)
for lab_v, name in [(1, 'anomalous'), (0, 'normal')]:
    sub = te[te.label_binary == lab_v]
    ex = np.mean([tuple(s) in tr_exact for s in sub.template_seq]) if len(sub) else float('nan')
    ms = np.mean([tuple(sorted(Counter(s).items())) in tr_multi for s in sub.template_seq]) if len(sub) else float('nan')
    print(f"  TEST {name:9s} windows: {len(sub):,} | exact sequence in train: {ex:.4f} | multiset in train: {ms:.4f}")
print(f"  templates: {V:,} total | in train {len(tr_vocab):,} | appearing only in test {len(te_only):,}")
meta.update(windows=int(len(full)), anomalous_windows=int(full.label_binary.sum()), split_counts=counts, V=V,
            templates_test_only=len(te_only), split_rule='BGL chunk rule: train 0,2,3,4,5,6,9 | val 1 | test 7,8')
save_meta()
if not g_split: raise SystemExit("STOP: a split has no anomalous windows -- paste output back.")
print("\nSaved to", TB_DIR, ":", sorted(os.listdir(TB_DIR)))
