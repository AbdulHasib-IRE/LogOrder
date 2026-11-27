# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 15 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 8A-CHECK — Thunderbird parse audit before any model is trained (CPU runtime, ~3 min).
#   Reads only what Cell 8A saved. Changes nothing on Drive except one CSV of findings.
#   Checks: (1) the jump from 1,053 to 6,441 templates between lines 5M and 6M;
#           (2) the 8% of lines whose component token does not end with ':';
#           (3) whether anomalous lines are identified by template identity alone;
#           (4) the time span of each chunk and the split anomaly rates.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, gzip, json, re
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird')
z = np.load(os.path.join(TB_DIR, 'tb_parsed.npz')); labels, tids = z['labels'], z['tids']
tdict = pd.read_csv(os.path.join(TB_DIR, 'tb_template_dict_th0.4.csv')).set_index('template_id')
full = pd.read_pickle(os.path.join(TB_DIR, 'tb_windows_full.pkl'))
meta = json.load(open(os.path.join(TB_DIR, 'tb_meta.json')))
V = len(tdict); n = len(tids)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 110)

# (1) template size distribution and the 5M-6M burst ---------------------------------------
cnt = np.bincount(tids, minlength=V + 1)[1:]
print("(1) TEMPLATE SIZES")
for k in [1, 2, 5, 10, 100]:
    m = cnt <= k
    print(f"  templates used by <= {k:>3} lines: {int(m.sum()):>5,} of {V:,} | lines they cover: {int(cnt[m].sum()):>9,} ({cnt[m].sum()/n:.4%})")
first_line = np.full(V + 1, -1, dtype=np.int64)
order = np.argsort(tids, kind='stable')
u, start = np.unique(tids[order], return_index=True)
first_line[u] = order[start]
burst = np.where((first_line >= 5_000_000) & (first_line < 6_000_000))[0]
bl = np.isin(tids, burst)
wl = np.where(bl)[0]
print(f"  templates first seen between line 5,000,000 and 6,000,000: {len(burst):,}; lines using them: "
      f"{int(bl.sum()):,} (anomalous {int(labels[bl].sum()):,}); first/last such line: "
      f"{(int(wl.min()), int(wl.max())) if len(wl) else 'none'}")
bt = tdict.loc[burst].sort_values('count', ascending=False)
print("  largest burst templates:"); print(bt.head(8).to_string())
print("  random single-use burst templates:")
print(bt[bt['count'] == 1].sample(min(6, int((bt['count'] == 1).sum())), random_state=0).to_string())

# raw-line samples (one pass over the gz file)
want_burst = set(np.where(bl)[0][::max(1, int(bl.sum()) // 6)][:6].tolist())
nocolon, vapi, burst_raw = [], [], []
with gzip.open(os.path.join(TB_DIR, 'thunderbird_first10M.log.gz'), 'rt', errors='ignore') as f:
    for i, line in enumerate(f):
        parts = line.rstrip('\n').split(None, 8)
        comp = parts[8].split(' ', 1)[0] if len(parts) > 8 else ''
        if not comp.endswith(':') and len(nocolon) < 10 and i % 4999 == 0: nocolon.append(line.rstrip()[:200])
        if parts[0] == 'VAPI' and len(vapi) < 4 and i % 1999 == 0: vapi.append(line.rstrip()[:200])
        if i in want_burst: burst_raw.append(line.rstrip()[:200])
print("  raw lines that use burst templates:"); [print("   ", l) for l in burst_raw]

# (2) component tokens without ':' -----------------------------------------------------------
print("\n(2) LINES WHOSE COMPONENT TOKEN DOES NOT END WITH ':' (sample):")
for l in nocolon: print("   ", l)

# (3) are anomalous lines identified by template alone? --------------------------------------
an_t = Counter(tids[labels == 1].tolist()); nm_t = set(np.unique(tids[labels == 0]).tolist())
pure = [t for t in an_t if t not in nm_t]
print(f"\n(3) templates seen on anomalous lines: {len(an_t):,}; of these never seen on a normal line: {len(pure):,}; "
      f"anomalous lines carrying such a template: {sum(an_t[t] for t in pure):,} of {int(labels.sum()):,}")
top_an = pd.DataFrame([(t, c, tdict.loc[t, 'count'], tdict.loc[t, 'template_str'][:100]) for t, c in an_t.most_common(6)],
                      columns=['template_id', 'anomalous_lines', 'all_lines', 'template_str'])
print(top_an.to_string(index=False))
print("  raw VAPI lines:"); [print("   ", l) for l in vapi]
pure_set = set(pure)
win_pure = np.array([any(t in pure_set for t in s) for s in full.template_seq.values])
print(f"  anomalous windows containing an anomaly-only template: {int((win_pure & (full.label_binary.values == 1)).sum()):,} of "
      f"{int(full.label_binary.sum()):,}; normal windows containing one: {int((win_pure & (full.label_binary.values == 0)).sum()):,}")

# (4) time span per chunk and alternative splits for reference -------------------------------
print("\n(4) CHUNKS")
dates = {}
with gzip.open(os.path.join(TB_DIR, 'thunderbird_first10M.log.gz'), 'rt', errors='ignore') as f:
    starts = set(full.groupby('chunk').start_line_idx.min().tolist()) | {n - 1}
    for i, line in enumerate(f):
        if i in starts: dates[i] = line.split(None, 3)[2]
ch = full.groupby('chunk').agg(windows=('label_binary', 'size'), anomalous=('label_binary', 'sum'),
                               first_line=('start_line_idx', 'min')).reset_index()
ch['first_date'] = ch.first_line.map(dates)
print(ch.to_string(index=False), "| last line date:", dates.get(n - 1))
k = len(full); a = full.label_binary.values
for name, cuts in [('chronological 70/15/15', (int(.70 * k), int(.85 * k)))]:
    tr_, va_, te_ = a[:cuts[0]], a[cuts[0]:cuts[1]], a[cuts[1]:]
    print(f"  for reference, {name}: train {len(tr_):,} ({int(tr_.sum()):,} anomalous) | val {len(va_):,} "
          f"({int(va_.sum()):,}) | test {len(te_):,} ({int(te_.sum()):,})")
print(f"  pre-declared BGL chunk rule (used): {meta['split_counts']}")
pd.DataFrame(dict(item=['templates', 'templates_le1', 'burst_templates', 'burst_lines', 'anomaly_only_templates',
                        'anomalous_lines_anomaly_only_template'],
                  value=[V, int((cnt <= 1).sum()), len(burst), int(bl.sum()), len(pure), sum(an_t[t] for t in pure)])
             ).to_csv(os.path.join(TB_DIR, 'tb_parse_audit.csv'), index=False)
print("\nSaved tb_parse_audit.csv")
