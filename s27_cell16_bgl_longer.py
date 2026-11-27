# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 27 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 16 — BGL supervised BiLSTM trained LONGER, ID input and text input (GPU: T4 or L4). Last training cell.
#   The one place where the original order helped a model is the BGL supervised BiLSTM (Cell 7, ID input:
#   F1 -0.073 / -0.063 at epoch 10; Cell 15, text input: -0.053 / -0.090). Cells 15B / 15C showed that such gaps can
#   be a training-length effect: shuffled data was learnt more slowly, and the gap shrank (Thunderbird) or vanished
#   (HDFS) by epoch 20-30. In Cell 7 the BGL BiLSTM was still improving at epoch 10 in every condition (F1 0.64 -> 0.80
#   from epoch 5 to 10, training loss still falling). This cell trains both BGL BiLSTMs for 30 epochs, evaluated at
#   10, 20 and 30, training loss logged every epoch: id_bilstm = Cell 7 architecture (learned 32-d ID embedding),
#   sem_bilstm = Cell 15 architecture (frozen MiniLM template embedding). 15 seeds x 3 conditions x 2 inputs.
#   Cell 7 ran on an L4, this cell on a T4, so id_bilstm epoch-10 numbers can differ slightly from Cell 7.
#   Restart-safe: finished runs are skipped.
# ================================================================================
# [Colab shell line, kept as a comment; install packages from requirements.txt] !pip install -q sentence-transformers

from google.colab import drive
drive.mount('/content/drive')

import os, time, json, pickle, hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
from importlib.metadata import version

assert torch.cuda.is_available(), "No GPU -- connect a GPU runtime (T4 or L4) before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| sentence-transformers",
      version('sentence-transformers'), "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
EMB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'embeddings'); os.makedirs(EMB_DIR, exist_ok=True)
RES_CSV = os.path.join(REV_DIR, 'R2_16_bgl_long_results.csv')
EP_CSV = os.path.join(REV_DIR, 'R2_16_bgl_long_epoch_log.csv')
SEEDS15 = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
SEEDS_BY_DS = {'BGL': SEEDS15}
ARCHS = ['id_bilstm', 'sem_bilstm']
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
PER_SESSION_SEED, BATCH, LR, EVAL_EPOCHS = 2027, 512, 1e-3, (10, 20, 30)
MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'thr', 'val_f1', 'train_loss', 'secs']
KEY = ['dataset', 'arch', 'condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data on the main splits (as Cells 3, 7 and 8B) ----------------------------
def pack(seqs, T=100):
    n = len(seqs); X = np.zeros((n, T), dtype=np.int64); L = np.zeros(n, dtype=np.int64)
    for i, q in enumerate(seqs):
        a = np.asarray(q[:T], dtype=np.int64); X[i, :len(a)] = a; L[i] = len(a)
    return X, L

def load(ds):
    if ds == 'HDFS':
        with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
            pk = pickle.load(f)
        R = pk['representations']
        D = {s: dict(X=R[s]['ordered'].astype(np.int64), L=R[s]['seq_lengths'].astype(np.int64),
                     y=np.asarray(R[s]['labels']).astype(int), freq=R[s]['freq'].astype(np.float32))
             for s in ['train', 'val', 'test']}
        master = np.asarray(pk['master_permutation']); del pk, R          # the permutation Cells 3-7 used
        td = pd.read_csv(os.path.join(PROCESSED_DIR, 'template_dict_th0.4.csv'))
        text = dict(zip(td.template_id.astype(int), td.template_str.astype(str)))
        V, expect = 45, (402542, 86259, 86260)
    elif ds == 'BGL':
        w = pd.concat([pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']],
                      ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
        w['chunk'] = pd.cut(w.index, bins=10, labels=False)
        D = {}
        for s, ch in {'train': (0, 2, 3, 4, 5, 6, 9), 'val': (1,), 'test': (7, 8)}.items():
            d = w[w['chunk'].isin(ch)].reset_index(drop=True)
            X, L = pack(d['template_seq'].values); D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int))
        with open(os.path.join(PROCESSED_DIR, 'bgl_id_remapping.pkl'), 'rb') as f:
            o2n = pickle.load(f)['old_to_new']
        cd = pd.read_csv(os.path.join(PROCESSED_DIR, 'bgl_template_dict_collapsed_th0.4.csv'))
        ctext = dict(zip(cd.template_id.astype(int), cd.template_str.astype(str)))
        text = {int(new): ctext[int(old)] for old, new in o2n.items()}
        V, master, expect = 527, np.random.RandomState(2026).permutation(100), (33236, 4748, 9496)
    else:
        D = {}
        for s in ['train', 'val', 'test']:
            d = pd.read_pickle(os.path.join(TB_DIR, f'tb_sessions_{s}.pkl')).sort_values('start_line_idx').reset_index(drop=True)
            X, L = pack(d['template_seq'].values); D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int))
        td = pd.read_csv(os.path.join(TB_DIR, 'tb_template_dict_th0.4.csv'))
        text = dict(zip(td.template_id.astype(int), td.template_str.astype(str)))
        V = int(json.load(open(os.path.join(TB_DIR, 'tb_meta.json')))['V'])
        master, expect = np.random.RandomState(2026).permutation(100), (70000, 10000, 20000)
    return V, master, D, text, expect

def embeddings(ds, V, text):
    path = os.path.join(EMB_DIR, f'{ds}_MiniLM_L6_v2.npz')
    strings = [text[i] for i in range(1, V + 1)]
    sha = hashlib.sha256('\n'.join(strings).encode()).hexdigest()
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if str(z['strings_sha256']) == sha: return z['E'], sha, 'loaded'
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(MODEL_NAME, device='cuda')
    E = np.zeros((V + 1, st.get_sentence_embedding_dimension()), dtype=np.float32)     # row 0 = padding
    E[1:] = st.encode(strings, batch_size=256, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    np.savez_compressed(path, E=E, strings_sha256=sha, model=MODEL_NAME)
    del st; torch.cuda.empty_cache()
    return E, sha, 'computed'

def apply_condition(D, cond, master):
    rng = np.random.RandomState(PER_SESSION_SEED)
    out = {}
    for s in ['train', 'val', 'test']:
        X, L = D[s]['X'], D[s]['L']
        if cond == 'semantic':
            out[s] = X; continue
        Y = np.zeros_like(X)
        for i in range(len(L)):
            l = int(L[i])
            order = master[master < l] if cond == 'shuffled_fixed' else rng.permutation(l)
            Y[i, :l] = X[i, :l][order]
        out[s] = Y
    return out

def subset_masks(D, ds):
    seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]
    n_tr, n = len(D['train']['y']), len(D['test']['y'])
    tr_exact = {seq('train', i).tobytes() for i in range(n_tr)}
    if ds == 'HDFS':                                  # as Cell 7: event-count vectors saved with the HDFS data
        mk = lambda s, i: D[s]['freq'][i].tobytes()
    else:                                             # as Cells 7 / 8B: counts of the window itself (= sorted window)
        mk = lambda s, i: np.sort(seq(s, i)).tobytes()
    tr_multi = {mk('train', i) for i in range(n_tr)}
    m = {'full': np.ones(n, bool),
         'exact_novel': np.array([seq('test', i).tobytes() not in tr_exact for i in range(n)]),
         'multiset_novel': np.array([mk('test', i) not in tr_multi for i in range(n)])}
    if ds == 'HDFS':
        pre = set()
        for b in {seq('train', i).tobytes() for i in np.where(D['train']['y'] == 0)[0]}:
            a = np.frombuffer(b, dtype=np.int64)
            for k in range(1, len(a)): pre.add(a[:k].tobytes())
        yt = D['test']['y']; an, nm = yt == 1, yt == 0
        tp = np.array([seq('test', i).tobytes() in pre for i in range(n)])
        m.update({'prefix_anoms': nm | (an & tp), 'other_anoms': nm | (an & ~tp)})
    return m

# ---------------------------- models: Cell 7 attention-BiLSTM with ID input, and with frozen semantic input ----------------------------
class SupBiLSTM(nn.Module):                      # identical to Cell 7
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V + 1, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, 64, batch_first=True, bidirectional=True)
        self.att = nn.Linear(128, 1)
        self.out = nn.Linear(128, 1)
    def forward(self, x, L):
        T = x.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), L.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.lstm(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=T)
        mask = torch.arange(T, device=x.device)[None, :] < L[:, None]
        a = self.att(o).squeeze(-1).masked_fill(~mask, float('-inf'))
        w = torch.softmax(a, 1).unsqueeze(-1)
        return self.out((w * o).sum(1)).squeeze(-1)

class SemBiLSTM(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(E), freeze=True, padding_idx=0)
        self.lstm = nn.LSTM(E.shape[1], 64, batch_first=True, bidirectional=True)
        self.att = nn.Linear(128, 1)
        self.out = nn.Linear(128, 1)
    def forward(self, x, L):
        T = x.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), L.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = self.lstm(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(o, batch_first=True, total_length=T)
        mask = torch.arange(T, device=x.device)[None, :] < L[:, None]
        a = self.att(o).squeeze(-1).masked_fill(~mask, float('-inf'))
        w = torch.softmax(a, 1).unsqueeze(-1)
        return self.out((w * o).sum(1)).squeeze(-1)

@torch.no_grad()
def sup_scores(model, X, L, bs=1024):
    model.eval()
    out = np.zeros(len(X), dtype=np.float64)
    for b in range(0, len(X), bs):
        out[b:b+bs] = model(torch.from_numpy(X[b:b+bs]).to(dev), torch.from_numpy(L[b:b+bs]).to(dev)).float().cpu().numpy()
    return out

def tune_threshold(score, y):
    order = np.argsort(-score, kind='mergesort'); s = score[order]; yy = y[order]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp, fp = tp[last], fp[last]
    prec = tp / np.maximum(tp + fp, 1); rec = tp / max(int(yy.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return float(s[last[i]]), float(f1[i])

def metrics(y, pred, score, mask):
    y, pred, score = y[mask], pred[mask], score[mask]
    n_anom, n_norm = int(y.sum()), int((y == 0).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0) if n_anom else (np.nan,) * 4
    both = n_anom > 0 and n_norm > 0
    return dict(n=int(mask.sum()), n_anom=n_anom, precision=p, recall=r, f1=f1,
                fpr=fp / n_norm if n_norm else np.nan, fp=fp,
                auroc=roc_auc_score(y, score) if both else np.nan,
                auprc=average_precision_score(y, score) if both else np.nan)

def run(ds, arch, cond, seed, E, V, C, D, masks):
    ARCH = f'{arch}_30ep'
    torch.manual_seed(seed); np.random.seed(seed)
    model = (SupBiLSTM(V) if arch == 'id_bilstm' else SemBiLSTM(E)).to(dev)
    ytr = D['train']['y']
    pw = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    Xtr = torch.from_numpy(C['train']).to(dev); Ltr = torch.from_numpy(D['train']['L']).to(dev)
    Ytr = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    gen = torch.Generator().manual_seed(seed); n = len(ytr); t0 = time.time(); f = None
    for ep in range(1, max(EVAL_EPOCHS) + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xtr[idx], Ltr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        pd.DataFrame([dict(dataset=ds, arch=arch, condition=cond, seed=seed, epoch=ep, train_loss=tot / nb)]).to_csv(
            EP_CSV, mode='a', header=not os.path.exists(EP_CSV), index=False)
        if ep in EVAL_EPOCHS:
            vs = sup_scores(model, C['val'], D['val']['L']); ts = sup_scores(model, C['test'], D['test']['L'])
            thr, vf1 = tune_threshold(vs, D['val']['y']); pred = (ts >= thr).astype(int)
            rows = []
            for sub, m in masks.items():
                r = {c: np.nan for c in COLS}
                r.update(dict(dataset=ds, arch=arch, condition=cond, seed=seed, epoch=ep, subset=sub,
                              **metrics(D['test']['y'], pred, ts, m), thr=thr, val_f1=vf1, train_loss=tot / nb,
                              secs=time.time() - t0))
                rows.append(r)
            np.savez_compressed(os.path.join(PRED_DIR, f'{ds}_{ARCH}_{cond}_seed{seed}_ep{ep}.npz'),
                                val_scores=vs.astype(np.float32), test_scores=ts.astype(np.float32), thr=thr)
            pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
            f = rows[0]
            print(f"  {ds:4s} {ARCH:15s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} P={f['precision']:.4f} "
                  f"R={f['recall']:.4f} AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} thr={thr:.3f} | "
                  f"exact-novel F1={rows[1]['f1']:.4f}  ({time.time()-t0:.0f}s)")
    del model, opt, Xtr, Ltr, Ytr; torch.cuda.empty_cache()
    return f

# ---------------------------- restart safety ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    fin = prev[prev.epoch == max(EVAL_EPOCHS)]
    need = fin.groupby(KEY).dataset.first().map({'BGL': 3})
    n_sub = fin.groupby(KEY).subset.nunique()
    done = set(n_sub[n_sub >= need].index)
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)
if os.path.exists(EP_CSV):                       # drop the loss log of runs that did not finish
    e = pd.read_csv(EP_CSV); e[e[KEY].apply(tuple, axis=1).isin(done)].to_csv(EP_CSV, index=False)
total = sum(len(s) * len(CONDITIONS) * len(ARCHS) for s in SEEDS_BY_DS.values())
print(f"runs already complete: {len(done)} of {total}")

# ---------------------------- main loop ----------------------------
t_all = time.time()
for ds in ['BGL']:
    todo = [(a, c, s) for c in CONDITIONS for a in ARCHS for s in SEEDS_BY_DS[ds] if (ds, a, c, s) not in done]
    if not todo:
        print(f"{ds}: all runs done"); continue
    t0 = time.time(); V, master, D, text, expect = load(ds)
    used = np.unique(np.concatenate([D[s]['X'][D[s]['X'] > 0] for s in D]))
    sizes = tuple(len(D[s]['y']) for s in ['train', 'val', 'test'])
    ok_data = (sizes == expect and int(used.max()) <= V and all(int(i) in text for i in range(1, V + 1))
               and np.array_equal(np.sort(master), np.arange(len(master))) and len(master) >= int(D['train']['L'].max()))
    E, sha, how = embeddings(ds, V, text)
    ok_emb = E.shape == (V + 1, 384) and np.isfinite(E).all() and not E[0].any() and (np.abs(E[1:]).sum(1) > 0).all()
    masks = subset_masks(D, ds)
    print("=" * 120)
    print(f"{ds}: V={V}, (n, anomalous) = {[(len(D[s]['y']), int(D[s]['y'].sum())) for s in ['train', 'val', 'test']]} | "
          f"templates with text {sum(1 for i in range(1, V + 1) if i in text)}/{V}, distinct strings "
          f"{len(set(text[i] for i in range(1, V + 1)))} | embeddings {how} {E.shape}, sha {sha[:12]} | "
          f"GATE data: {'PASS' if ok_data else 'FAIL'} | GATE embeddings: {'PASS' if ok_emb else 'FAIL'}  ({time.time()-t0:.0f}s)")
    print(f"  example: id 1 -> {text[1][:90]!r}")
    if not (ok_data and ok_emb): raise SystemExit("STOP: data or embedding gate failed -- paste output back.")
    print("=" * 120)
    for cond in CONDITIONS:
        jobs = [(a, s) for a, c, s in todo if c == cond]
        if not jobs: continue
        C = apply_condition(D, cond, master)
        chk = np.random.RandomState(0).choice(len(D['test']['y']), min(200, len(D['test']['y'])), replace=False)
        same = all(np.array_equal(np.sort(C['test'][i, :D['test']['L'][i]]), np.sort(D['test']['X'][i, :D['test']['L'][i]]))
                   for i in chk)
        print(f"-- {ds} {cond}: runs to do {len(jobs)} | GATE same events per session: {'PASS' if same else 'FAIL'}")
        if not same: raise SystemExit("STOP: condition gate failed -- paste output back.")
        for arch, seed in jobs:
            f = run(ds, arch, cond, seed, E, V, C, D, masks)
            if seed == 42 and cond == 'semantic' and not (f['auroc'] > 0.6):
                raise SystemExit(f"STOP: {ds} {arch} semantic seed 42 has test AUROC {f['auroc']:.3f} -- paste output back.")
        del C; torch.cuda.empty_cache()
    del D

# ---------------------------- summary and tests (same rules as Cell 13) ----------------------------
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run_ = 0.0
    for k, i in enumerate(order):
        run_ = max(run_, min(1.0, (m - k) * p[i])); adj[i] = run_
    return adj

def paired_tests(P, label, margin):
    """P: seeds x conditions table of one metric. Shuffled minus semantic order, as Cell 13."""
    out = []
    for other in ['shuffled_fixed', 'shuffled_session']:
        d = (P[other] - P['semantic']).dropna(); n = len(d); se = d.std(ddof=1) / np.sqrt(n)
        pw_ = 1.0 if np.all(d == 0) else stats.wilcoxon(d).pvalue
        pt = stats.ttest_1samp(d, 0).pvalue if se > 0 else 1.0
        if margin is None: ptost = np.nan
        elif se > 0: ptost = max(1 - stats.t.cdf((d.mean() + margin) / se, n - 1), stats.t.cdf((d.mean() - margin) / se, n - 1))
        else: ptost = float(abs(d.mean()) >= margin)
        out.append(dict(**label, comparison=f'{other} - semantic', n=n, sem_mean=P['semantic'].mean(), other_mean=P[other].mean(),
                        diff=d.mean(), ci95_lo=d.mean() - stats.t.ppf(0.975, n - 1) * se, ci95_hi=d.mean() + stats.t.ppf(0.975, n - 1) * se,
                        test='wilcoxon' if n >= 6 else 'paired t', p_main=pw_ if n >= 6 else pt, p_tost=ptost))
    return out

def finish(T, by):
    for _, i in T.groupby(by).groups.items():
        T.loc[i, 'p_main_holm'] = holm(T.loc[i, 'p_main'].values)
        ok = T.loc[i, 'p_tost'].notna()
        T.loc[i, 'p_tost_holm'] = np.nan
        if ok.any(): T.loc[i[ok.values], 'p_tost_holm'] = holm(T.loc[i[ok.values], 'p_tost'].values)
    T['verdict'] = np.where(T.p_main_holm < 0.05, np.where(T['diff'] > 0, 'shuffled better', 'semantic better'),
                            np.where(T.p_tost_holm < 0.05, 'equivalent', np.where(T.p_tost.isna(), 'not significant (no margin set)', 'inconclusive')))
    T['within_margin'] = np.where(T.p_tost.isna(), 'no margin', np.where(T.p_tost_holm < 0.05, 'yes', 'no'))   # a difference can be real and still inside the margin
    return T

MARGIN = {'f1': 0.05, 'auroc': 0.01, 'auprc': None}      # AUPRC has no pre-declared margin: no equivalence claim
res = pd.read_csv(RES_CSV); full = res[res.subset == 'full']
rows = []
for arch in ARCHS:
    for ep in EVAL_EPOCHS:
        for metric in ['f1', 'auroc', 'auprc']:
            P = full[(full.arch == arch) & (full.epoch == ep)].pivot_table(index='seed', columns='condition', values=metric)
            rows += paired_tests(P, dict(dataset='BGL', arch=arch, epoch=ep, metric=metric), MARGIN[metric])
T = finish(pd.DataFrame(rows), ['arch', 'metric'])        # Holm within input type and metric (3 epochs x 2 comparisons)
T.to_csv(os.path.join(REV_DIR, 'R2_16_bgl_long_tests.csv'), index=False)
means = full.groupby(['arch', 'epoch', 'condition']).agg(seeds=('seed', 'nunique'), f1=('f1', 'mean'), precision=('precision', 'mean'),
                                                 recall=('recall', 'mean'), auroc=('auroc', 'mean'), auprc=('auprc', 'mean')).unstack('condition')
ep_log = pd.read_csv(EP_CSV)
loss = ep_log[ep_log.epoch.isin([1, 5, 10, 15, 20, 25, 30])].pivot_table(index=['arch', 'epoch'], columns='condition', values='train_loss', aggfunc='mean')
means.to_csv(os.path.join(REV_DIR, 'R2_16_bgl_long_summary.csv'))

print("\n" + "=" * 120); print("BGL, supervised BiLSTM (ID input and text input), 30 epochs — means over seeds, full test set"); print("=" * 120)
print(means.round(4).to_string())
print("\nMean training loss by epoch (BCE with pos_weight)"); print(loss.round(4).to_string())
print("\nTESTS — shuffled minus semantic order at epochs 10 / 20 / 30 (Holm within input type and metric; AUPRC has no equivalence margin)")
print(T.drop(columns=['p_main', 'p_tost']).round(4).to_string(index=False))
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
