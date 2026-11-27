# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 23 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 13 — Statistics for the whole study (CPU runtime; no GPU needed). Reads only saved files.
#   Part A  integrity: every result file complete (seeds, epochs, subsets), no duplicate or NaN rows.
#   Part B  main comparisons on the main splits (HDFS, BGL, Thunderbird; every model; epochs 5 and final):
#           paired differences (shuffled minus semantic) over seeds, 95% CI, Wilcoxon signed-rank, paired t,
#           Vargha-Delaney A12, TOST equivalence (F1 margin +-0.05, declared in the submitted paper;
#           AUROC margin +-0.01, set after the first 15 BGL seeds were seen), Holm correction per family.
#           BGL LSTM is also tested on the 105 T4 seeds alone and the 15 L4 seeds alone.
#   Part C  sensitivity (Cell 11B), alternative splits (Cell 12): same tests with 5 seeds (exploratory).
#   Part D  why one HDFS permutation does not leak length: for each early-stop anomaly, the worst rank of its next
#           events among the continuations seen in normal training after the same permuted prefix (a perfect memoriser).
#   Part E  session-level bootstrap (1,000 resamples of test sessions) of the seed-averaged F1 difference,
#           after re-computing every run's F1 from its saved scores and checking it against the CSV.
#   Part F  order-free reference (random forest) beside every sequence model, all settings.
#   Output: For Journal/revision_R2/R2_13_*.csv
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, json, pickle, warnings
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings('ignore', category=RuntimeWarning)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
OUT = lambda name: os.path.join(REV_DIR, f'R2_13_{name}.csv')
MARGIN = {'f1': 0.05, 'auroc': 0.01}
FINAL_EP = {'lstm': 20, 'lstm_eos': 20, 'attn': 20, 'attn_eos': 20, 'sup_bilstm': 10, 'sup_trans': 10}
CONDS = ['semantic', 'shuffled_fixed', 'shuffled_session']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None); pd.set_option('display.max_rows', 400)
t_all = time.time(); problems = []

# ================================================================================
# PART A — load and check every result file
# ================================================================================
rd = lambda f: pd.read_csv(os.path.join(REV_DIR, f))
NCOL = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'f1', 'auroc', 'auprc', 'precision', 'recall', 'fpr']
parts = [rd('R2_03_lstm_results.csv').assign(src='Cell 3'), rd('R2_04_eos_results.csv').assign(src='Cell 4'),
         rd('R2_05_attn_results.csv').assign(src='Cell 5'), rd('R2_07_sup_results.csv').assign(src='Cell 7'),
         rd('R2_08_tb_neural.csv').assign(src='Cell 8B'), rd('R2_10_bgl_lstm_seeds.csv').assign(src='Cell 10')]
M = pd.concat([p[NCOL + ['src']] for p in parts], ignore_index=True)
M['arch'] = M['arch'].replace({'bilstm': 'sup_bilstm', 'trans': 'sup_trans'})
KEYS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset']
dup = int(M.duplicated(KEYS).sum())
print("PART A — integrity of the main result files")
print(f"  rows {len(M):,} | duplicate (dataset, arch, condition, seed, epoch, subset) rows: {dup}")
if dup: problems.append(f"{dup} duplicate rows in main results")
grp = (M[M.subset == 'full'].groupby(['dataset', 'arch', 'epoch', 'condition'])
       .agg(seeds=('seed', 'nunique'), nan_f1=('f1', lambda x: int(x.isna().sum())), nan_auroc=('auroc', lambda x: int(x.isna().sum())))
       .reset_index())
seed_tab = grp.pivot_table(index=['dataset', 'arch', 'epoch'], columns='condition', values='seeds').astype(int)
print(seed_tab.to_string())
bad = grp[(grp.nan_f1 > 0) | (grp.nan_auroc > 0)]
if len(bad): problems.append(f"NaN F1/AUROC in {len(bad)} groups"); print(bad.to_string(index=False))
uneq = seed_tab[seed_tab.nunique(axis=1) > 1]
if len(uneq): problems.append("unequal seed counts across conditions"); print("  UNEQUAL:", uneq.to_string())
exp_seeds = {('BGL', 'lstm'): 120}
for (ds, arch, ep), row in seed_tab.iterrows():
    e = exp_seeds.get((ds, arch), 15)
    if row.min() != e: problems.append(f"{ds} {arch} ep{ep}: {row.min()} seeds, expected {e}")
S11 = rd('R2_11_sens_results.csv'); S12 = rd('R2_12_split_results.csv'); P9 = rd('R2_09_perm_results.csv')
R11c = rd('R2_11c_rf_sens_results.csv')
checks = [('Cell 9 permutations', P9.groupby(['arch', 'perm', 'seed']).ngroups, 60, P9.duplicated(['arch', 'perm', 'seed', 'epoch', 'subset']).sum()),
          ('Cell 11B sensitivity', S11.groupby(['variant', 'arch', 'condition', 'seed']).ngroups, 180,
           S11.duplicated(['variant', 'arch', 'condition', 'seed', 'epoch', 'subset']).sum()),
          ('Cell 11C forests', R11c.groupby(['variant', 'seed']).ngroups, 35, R11c.duplicated(['variant', 'seed', 'subset']).sum()),
          ('Cell 12 splits', S12.groupby(['variant', 'arch', 'condition', 'seed']).ngroups, 90,
           S12.duplicated(['variant', 'arch', 'condition', 'seed', 'epoch', 'subset']).sum())]
for name, got, exp, d in checks:
    print(f"  {name:22s}: runs {got} of {exp}, duplicate rows {int(d)}")
    if got != exp or d: problems.append(f"{name}: {got}/{exp} runs, {int(d)} duplicates")
for name, df in [('Cell 11B', S11), ('Cell 12', S12)]:
    n = int(df[df.subset == 'full'][['f1', 'auroc']].isna().sum().sum())
    if n: problems.append(f"{name}: {n} NaN F1/AUROC values")
print("GATE all result files complete and clean:", 'PASS' if not problems else 'FAIL -> ' + '; '.join(problems))
if problems: raise SystemExit("STOP: integrity problems -- paste output back.")

# ================================================================================
# statistics helpers
# ================================================================================
def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = ~np.isnan(p)
    q = p[ok]; order = np.argsort(q); m = len(q); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * q[i])); adj[i] = run
    out[ok] = adj; return out

def a12(x, y):                                          # P(X > Y) + 0.5 P(X = Y); x = shuffled, y = semantic
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))

def paired(other, sem, metric):
    d = np.asarray(other) - np.asarray(sem); n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1); t90 = stats.t.ppf(0.95, n - 1)
    p_w = 1.0 if np.all(d == 0) else float(stats.wilcoxon(d, zero_method='wilcox').pvalue)
    p_t = 1.0 if se == 0 else float(stats.ttest_1samp(d, 0).pvalue)
    r = dict(n=n, mean_semantic=float(np.mean(sem)), mean_other=float(np.mean(other)), diff=m, sd_diff=sd,
             ci95_lo=m - tq * se, ci95_hi=m + tq * se, ci90_lo=m - t90 * se, ci90_hi=m + t90 * se,
             p_wilcoxon=p_w, p_ttest=p_t, a12=a12(other, sem), margin=MARGIN.get(metric, np.nan), p_tost=np.nan)
    if metric in MARGIN and se > 0:
        D = MARGIN[metric]
        r['p_tost'] = float(max(1 - stats.t.cdf((m + D) / se, n - 1), stats.t.cdf((m - D) / se, n - 1)))
    elif metric in MARGIN:
        r['p_tost'] = 0.0 if abs(m) < MARGIN[metric] else 1.0
    return r

def compare(df, group_cols, metrics, label_cols=()):
    rows = []
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        for metric in metrics:
            p = g.pivot_table(index='seed', columns='condition', values=metric)
            if 'semantic' not in p: continue
            for other in ['shuffled_fixed', 'shuffled_session']:
                if other not in p: continue
                q = p[['semantic', other]].dropna()
                if len(q) < 3: continue
                rows.append(dict(zip(group_cols, key), metric=metric, comparison=f'{other} - semantic',
                                 **paired(q[other].values, q['semantic'].values, metric)))
    return pd.DataFrame(rows)

def add_holm_and_verdict(T, family_cols):
    T = T.copy()
    for col in ['p_wilcoxon', 'p_ttest', 'p_tost']:
        T[col + '_holm'] = np.nan
        for _, idx in T.groupby(family_cols).groups.items():
            T.loc[idx, col + '_holm'] = holm(T.loc[idx, col].values)
    def verdict(r):
        sig = r['p_wilcoxon_holm'] < 0.05 if r['n'] >= 6 else r['p_ttest_holm'] < 0.05
        if sig: return 'shuffled better' if r['diff'] > 0 else 'semantic better'
        if not np.isnan(r['p_tost_holm']) and r['p_tost_holm'] < 0.05: return f"equivalent (+-{r['margin']})"
        return 'inconclusive'
    T['verdict'] = T.apply(verdict, axis=1)
    return T

# ================================================================================
# PART B — main comparisons
# ================================================================================
M['final'] = M['epoch'] == M['arch'].map(FINAL_EP)
main = M[M.subset.isin(['full', 'exact_novel', 'multiset_novel', 'prefix_anoms', 'other_anoms'])].copy()
main['epoch_kind'] = np.where(main['final'], 'final', 'epoch5')
main = main[(main.epoch == 5) | main.final]
TB_ = compare(main, ['dataset', 'arch', 'epoch_kind', 'subset'], ['f1', 'auroc', 'auprc'])
TB_['seeds_from'] = 'all'
bgl = main[(main.dataset == 'BGL') & (main.arch == 'lstm')]
L4_SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]          # Cell 3 (L4); Cell 10 used 1001-1105 (T4)
for tag, sel in [('T4 seeds 1001-1105', bgl.seed.between(1001, 1105)), ('L4 seeds (15)', bgl.seed.isin(L4_SEEDS))]:
    t = compare(bgl[sel], ['dataset', 'arch', 'epoch_kind', 'subset'], ['f1', 'auroc', 'auprc']); t['seeds_from'] = tag
    TB_ = pd.concat([TB_, t], ignore_index=True)
TB_ = add_holm_and_verdict(TB_, ['seeds_from', 'epoch_kind', 'subset', 'metric'])
TB_.to_csv(OUT('main_tests'), index=False)
show = ['dataset', 'arch', 'comparison', 'n', 'mean_semantic', 'mean_other', 'diff', 'ci95_lo', 'ci95_hi',
        'p_wilcoxon_holm', 'a12', 'p_tost_holm', 'verdict']
for metric in ['f1', 'auroc']:
    print("\n" + "=" * 140)
    print(f"PART B — main splits, final epoch, full test set, {metric.upper()} (diff = shuffled - semantic; Holm over this table)")
    print("=" * 140)
    s = TB_[(TB_.seeds_from == 'all') & (TB_.epoch_kind == 'final') & (TB_.subset == 'full') & (TB_.metric == metric)]
    print(s[show].round(4).to_string(index=False))
print("\nBGL LSTM by GPU (final epoch, full test set):")
s = TB_[(TB_.dataset == 'BGL') & (TB_.arch == 'lstm') & (TB_.epoch_kind == 'final') & (TB_.subset == 'full') & TB_.metric.isin(['f1', 'auroc'])]
print(s[['seeds_from', 'metric', 'comparison', 'n', 'diff', 'ci95_lo', 'ci95_hi', 'p_wilcoxon_holm', 'p_tost_holm', 'verdict']].round(4).to_string(index=False))
print("\nNever-seen test sessions (exact-novel), final epoch, F1:")
s = TB_[(TB_.seeds_from == 'all') & (TB_.epoch_kind == 'final') & (TB_.subset == 'exact_novel') & (TB_.metric == 'f1')]
print(s[show].round(4).to_string(index=False))
print("\nHDFS early-stop anomalies (prefix) vs the rest, final epoch, recall is in Part D; F1 on the prefix subset:")
s = TB_[(TB_.seeds_from == 'all') & (TB_.epoch_kind == 'final') & (TB_.subset == 'prefix_anoms') & (TB_.metric == 'f1')]
print(s[show].round(4).to_string(index=False))

# ================================================================================
# PART C — sensitivity and alternative splits (5 seeds; exploratory)
# ================================================================================
def final_rows(df):
    return df[(df.subset == 'full') & (df.epoch == df.arch.map(FINAL_EP))]
C11 = compare(final_rows(S11), ['variant', 'arch'], ['f1', 'auroc']); C11['study'] = 'sensitivity (Cell 11B)'
C12 = compare(final_rows(S12[S12.arch != 'random_forest']), ['variant', 'arch'], ['f1', 'auroc']); C12['study'] = 'split (Cell 12)'
CS = add_holm_and_verdict(pd.concat([C11, C12], ignore_index=True), ['study', 'metric'])
CS.to_csv(OUT('sensitivity_split_tests'), index=False)
print("\n" + "=" * 140)
print("PART C — sensitivity and alternative splits, final epoch, 5 seeds (Wilcoxon cannot go below p=0.0625 with 5 seeds;")
print("         the verdict uses the paired t-test, Holm over each study and metric)")
print("=" * 140)
print(CS[['study', 'variant', 'arch', 'metric', 'comparison', 'mean_semantic', 'mean_other', 'diff', 'ci95_lo', 'ci95_hi',
          'p_ttest_holm', 'p_tost_holm', 'verdict']].round(4).to_string(index=False))

# ================================================================================
# PART D — HDFS: why does a fixed permutation expose (or hide) the early-stop anomalies?
# ================================================================================
with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
    R = pickle.load(f)['representations']
H = {s: dict(X=R[s]['ordered'].astype(np.int64), L=R[s]['seq_lengths'].astype(np.int64),
             y=np.asarray(R[s]['labels']).astype(int)) for s in ['train', 'test']}
del R
seqH = lambda s, i: H[s]['X'][i, :H[s]['L'][i]]
normal_uniq = list({seqH('train', i).tobytes() for i in np.where(H['train']['y'] == 0)[0]})
pre_sem = set()
for b in normal_uniq:
    a = np.frombuffer(b, dtype=np.int64)
    for k in range(1, len(a)): pre_sem.add(a[:k].tobytes())
ytH = H['test']['y']
prefix_idx = [i for i in np.where(ytH == 1)[0] if seqH('test', i).tobytes() in pre_sem]
from collections import Counter, defaultdict
normal_count = Counter(seqH('train', i).tobytes() for i in np.where(H['train']['y'] == 0)[0])   # with multiplicity
PERMS = {'(semantic, identity)': None, 'P300_main': np.random.RandomState(2026).permutation(300),
         'P100_paper': np.random.RandomState(2026).permutation(100)}
PERMS.update({f'P300_s{k}': np.random.RandomState(k).permutation(300) for k in (11, 22, 33, 44)})
BIG = 10 ** 6                                            # rank for a continuation never seen in normal training
rows = []
for name, P in PERMS.items():
    pm = (lambda a: a) if P is None else (lambda a, P=P: a[P[P < len(a)]])
    nxt = defaultdict(Counter)                           # permuted prefix -> counts of the next event (normal training)
    for b, c in normal_count.items():
        a = pm(np.frombuffer(b, dtype=np.int64))
        for k in range(len(a)): nxt[a[:k].tobytes()][int(a[k])] += c
    maxrank, support = [], []
    for i in prefix_idx:
        a = pm(seqH('test', i)); worst = 1
        for k in range(len(a)):
            cnt = nxt.get(a[:k].tobytes())
            if cnt is None or int(a[k]) not in cnt: worst = BIG; break
            v = cnt[int(a[k])]; worst = max(worst, 1 + sum(1 for x in cnt.values() if x > v))
        maxrank.append(worst)
        support.append(sum(nxt[a.tobytes()].values()) if a.tobytes() in nxt else 0)   # normal sessions continuing from it
    mr = np.array(maxrank); sup = np.array(support)
    rows.append(dict(permutation=name, early_stop_anomalies=len(prefix_idx),
                     start_of_some_normal=float((sup > 0).mean()), median_normal_sessions_with_this_start=float(np.median(sup)),
                     memoriser_rank_le1=float((mr <= 1).mean()), memoriser_rank_le3=float((mr <= 3).mean()),
                     memoriser_rank_le10=float((mr <= 10).mean()), median_memoriser_rank=float(np.median(mr))))
    del nxt
PD_ = pd.DataFrame(rows)
rec = P9[(P9.arch == 'lstm') & (P9.subset == 'prefix_anoms')].groupby(['perm', 'epoch']).recall.mean().unstack()
rec.columns = [f'recall_prefix_ep{c}' for c in rec.columns]
lab = {'P300_main_T4': 'P300_main'}
rec.index = [lab.get(i, i) for i in rec.index]
sem = M[(M.dataset == 'HDFS') & (M.arch == 'lstm') & (M.condition == 'semantic') & (M.subset == 'prefix_anoms') &
        M.seed.isin([42, 123, 2026, 5, 7])].groupby('epoch').recall.mean()
rec.loc['(semantic, identity)'] = [sem.get(int(c.replace('recall_prefix_ep', '')), np.nan) for c in rec.columns]
PD_ = PD_.merge(rec, left_on='permutation', right_index=True, how='left')
PD_.to_csv(OUT('perm_mechanism'), index=False)
print("\n" + "=" * 140)
print(f"PART D — {len(prefix_idx)} HDFS early-stop test anomalies under each ordering. 'memoriser rank' = worst rank of each next event")
print("         among the continuations seen in normal training after the same (permuted) prefix: a perfect next-event memoriser")
print("         with top-K = 1, 3 or 10 would miss the anomaly when its rank is within K. Measured recall: LSTM without end token, 5 seeds.")
print("=" * 140)
print(PD_.round(4).to_string(index=False))

# ================================================================================
# PART E — session-level bootstrap of the seed-averaged F1 difference (final epoch)
# ================================================================================
def labels(ds):
    if ds == 'HDFS': return ytH
    if ds == 'BGL':
        w = pd.concat([pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']],
                      ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
        w['chunk'] = pd.cut(w.index, bins=10, labels=False)
        return w[w.chunk.isin((7, 8))]['label_binary'].values.astype(int)
    d = pd.read_pickle(os.path.join(TB_DIR, 'tb_sessions_test.pkl')).sort_values('start_line_idx')
    return d['label_binary'].values.astype(int)

def npz_name(ds, arch, cond, seed, ep):
    if ds == 'TB': return f'TB_{arch}_{cond}_seed{seed}_ep{ep}.npz'
    if arch.startswith('sup_'): return f'{ds}_sup_{arch[4:]}_{cond}_seed{seed}_ep{ep}.npz'
    return f'{ds}_{arch}_{cond}_seed{seed}_ep{ep}.npz'

def preds(ds, arch, cond, seed, ep):
    z = np.load(os.path.join(PRED_DIR, npz_name(ds, arch, cond, seed, ep)))
    ts = z['test_scores']
    if arch.startswith('sup_'): return (ts.astype(np.float64) >= float(z['thr'])).astype(np.float32)
    return (ts.astype(np.int64) > int(z['K'])).astype(np.float32)

def f1_from(tp, fp, fn):
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)

B, CH = 1000, 100
rng = np.random.RandomState(2026)
boot_rows, max_err, n_runs, n_exact, n_bad = [], 0.0, 0, 0, 0
csv_f1 = M[(M.subset == 'full') & M.final].set_index(['dataset', 'arch', 'condition', 'seed'])['f1']
print("\n" + "=" * 140); print(f"PART E — session-level bootstrap ({B} resamples of the test sessions), final epoch, F1"); print("=" * 140)
for ds in ['HDFS', 'BGL', 'TB']:
    y = labels(ds).astype(np.float32); n = len(y)
    for arch in sorted(M[M.dataset == ds].arch.unique()):
        ep = FINAL_EP[arch]
        seeds = sorted(M[(M.dataset == ds) & (M.arch == arch) & M.final].seed.unique())
        Pm = {}
        for cond in CONDS:
            P = np.stack([preds(ds, arch, cond, s, ep) for s in seeds], 1)          # n x seeds
            if P.shape[0] != n: raise SystemExit(f"STOP: {ds} {arch} saved scores have {P.shape[0]} rows, labels {n}")
            P64, y64 = P.astype(np.float64), y.astype(np.float64)[:, None]
            tp = (P64 * y64).sum(0); fp = (P64 * (1 - y64)).sum(0); fn = ((1 - P64) * y64).sum(0)
            err = np.abs(f1_from(tp, fp, fn) - csv_f1.loc[[(ds, arch, cond, s) for s in seeds]].values)
            lim = 2e-3 if arch.startswith('sup_') else 1e-6     # supervised scores were saved as float32 (ties at the threshold)
            n_runs += len(seeds); n_exact += int((err < 1e-9).sum()); n_bad += int((err >= lim).sum())
            max_err = max(max_err, float(err.max())); Pm[cond] = P
        acc = {c: [] for c in CONDS}
        for b0 in range(0, B, CH):
            idx = rng.randint(0, n, size=(CH, n))
            W = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float32)   # CH x n resample weights
            Wy, Wn = W * y[None, :], W * (1 - y[None, :])
            for c in CONDS:
                P = Pm[c]; tp = Wy @ P; fp = Wn @ P; fn = Wy.sum(1, keepdims=True) - tp
                acc[c].append(f1_from(tp, fp, fn).mean(1))
        F = {c: np.concatenate(acc[c]) for c in CONDS}
        for other in ['shuffled_fixed', 'shuffled_session']:
            d = F[other] - F['semantic']
            obs = float(csv_f1.loc[[(ds, arch, other, s) for s in seeds]].mean() - csv_f1.loc[[(ds, arch, 'semantic', s) for s in seeds]].mean())
            boot_rows.append(dict(dataset=ds, arch=arch, seeds=len(seeds), comparison=f'{other} - semantic', diff=obs,
                                  boot_ci95_lo=float(np.percentile(d, 2.5)), boot_ci95_hi=float(np.percentile(d, 97.5)),
                                  share_boot_above_0=float((d > 0).mean())))
BT = pd.DataFrame(boot_rows); BT.to_csv(OUT('bootstrap'), index=False)
print(f"GATE F1 re-computed from saved scores vs the CSV: {n_exact} of {n_runs} runs identical, max abs diff {max_err:.2e}, "
      f"runs beyond tolerance {n_bad}: {'PASS' if n_bad == 0 else 'FAIL'}")
print(BT.round(4).to_string(index=False))
if n_bad: raise SystemExit("STOP: saved scores do not reproduce CSV F1 -- paste output back.")

# ================================================================================
# PART F — order-free reference beside the sequence models
# ================================================================================
b2 = rd('R2_02_orderfree_baselines.csv'); b8 = rd('R2_08_tb_baselines.csv')
RF = pd.concat([b2, b8], ignore_index=True)
RF = RF[(RF.subset == 'full')].groupby(['dataset', 'arm']).agg(seeds=('seed', 'nunique'), f1=('f1', 'mean'),
                                                             auroc=('auroc', 'mean')).reset_index()
NN = (M[(M.subset == 'full') & M.final].groupby(['dataset', 'arch', 'condition'])
      .agg(f1=('f1', 'mean'), auroc=('auroc', 'mean')).reset_index())
NNp = NN.pivot_table(index=['dataset', 'arch'], columns='condition', values='f1')
print("\n" + "=" * 140); print("PART F — order-free baselines (main splits) and sequence models (final epoch), mean F1"); print("=" * 140)
print(RF.round(4).to_string(index=False)); print(NNp.round(4).to_string())
sens_rf = R11c[R11c.subset == 'full'].groupby('variant').f1.mean().rename('random_forest_f1')
sens_nn = final_rows(S11).groupby(['variant', 'arch', 'condition']).f1.mean().unstack()
print("\nSensitivity variants: random forest vs sequence models (F1)")
print(sens_nn.join(sens_rf, on='variant').round(4).to_string())
S12f = S12[(S12.subset == 'full') & ((S12.epoch == S12.arch.map(FINAL_EP)) | (S12.arch == 'random_forest'))]
split_tab = S12f.groupby(['variant', 'arch', 'condition']).agg(f1=('f1', 'mean'), auroc=('auroc', 'mean')).unstack()
print("\nAlternative splits (F1 / AUROC)"); print(split_tab.round(4).to_string())
print("\nAlternative-split leakage census"); print(rd('R2_12_split_census.csv').round(4).to_string(index=False))
RF.to_csv(OUT('orderfree_reference'), index=False)
NN.to_csv(OUT('sequence_model_means'), index=False)

print("\nFiles written:", sorted(f for f in os.listdir(REV_DIR) if f.startswith('R2_13_')))
print(f"Total time {(time.time() - t_all) / 60:.1f} min")
