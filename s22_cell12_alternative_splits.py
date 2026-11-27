# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 22 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 12 — Does the order result depend on the split? (GPU: T4 or L4)
#   Three alternative splits, everything else identical to the main cells:
#     BGL_chrono  : plain chronological 70/15/15 of the 47,480 windows (the Cell 0B split saved on Drive)
#                   instead of the 10-chunk rule
#     HDFS_random : random 70/15/15 of the 575,061 sessions (RandomState(2026)) instead of chronological
#                   -- the protocol that the leakage literature warns about
#     TB_chrono   : plain chronological 70/15/15 of the 100,000 Thunderbird windows instead of the chunk rule
#   Models: next-event LSTM (HDFS with end-of-session token, Cell 4), supervised BiLSTM (BGL, TB; Cell 7),
#           random forest on event counts (Cell 2). 3 conditions x 5 seeds for the sequence models.
#   For each split the cell first prints a leakage census (exact sequence / multiset of the test windows
#   already in train), the evidence for or against the random-split warning.
#   Order: BGL (fast), HDFS, Thunderbird (slowest). Restart-safe: finished runs are skipped.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, json, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

assert torch.cuda.is_available(), "No GPU -- connect a GPU runtime (T4 or L4) before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__,
      "| CPU cores", os.cpu_count())

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
TB_DIR = os.path.join(ROOT, 'For Journal', 'data', 'thunderbird')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds')
RES_CSV = os.path.join(REV_DIR, 'R2_12_split_results.csv')
CENSUS_CSV = os.path.join(REV_DIR, 'R2_12_split_census.csv')
SEEDS = [42, 123, 2026, 5, 7]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
PER_SESSION_SEED, BATCH, LR = 2027, 512, 1e-3
EPOCHS = {'lstm': (20, (5, 20)), 'lstm_eos': (20, (5, 20)), 'sup_bilstm': (10, (5, 10))}
VARIANTS = [('BGL_chrono', 'BGL', ['lstm', 'sup_bilstm']), ('HDFS_random', 'HDFS', ['lstm_eos']),
            ('TB_chrono', 'TB', ['lstm', 'sup_bilstm'])]
COLS = ['variant', 'dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'thr', 'val_f1', 'val_loss', 'train_loss', 'secs']
KEY = ['variant', 'arch', 'condition', 'seed']
LAST_EP = {'lstm': 20, 'lstm_eos': 20, 'sup_bilstm': 10, 'random_forest': 0}
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data for each alternative split ----------------------------
def pack(seqs, T):
    n = len(seqs); X = np.zeros((n, T), dtype=np.int64); L = np.zeros(n, dtype=np.int64)
    for i, q in enumerate(seqs):
        a = np.asarray(q[:T], dtype=np.int64); X[i, :len(a)] = a; L[i] = len(a)
    return X, L

def load_split(variant):
    if variant == 'BGL_chrono':                 # the Cell 0B chronological 70/15/15 split, used as saved
        D = {}
        for s in ['train', 'val', 'test']:
            d = pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')).sort_values('start_line_idx').reset_index(drop=True)
            X, L = pack(d['template_seq'].values, 100); D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int))
        expect = (33236, 7122, 7122)
        return 527, np.random.RandomState(2026).permutation(100), D, expect
    if variant == 'HDFS_random':                # all sessions in time order, then one random 70/15/15 split
        with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
            R = pickle.load(f)['representations']
        X = np.concatenate([R[s]['ordered'] for s in ['train', 'val', 'test']]).astype(np.int64)
        L = np.concatenate([R[s]['seq_lengths'] for s in ['train', 'val', 'test']]).astype(np.int64)
        y = np.concatenate([np.asarray(R[s]['labels']) for s in ['train', 'val', 'test']]).astype(int)
        del R
        n = len(y); p = np.random.RandomState(2026).permutation(n); n_tr, n_va = int(n * 0.70), int(n * 0.15)
        idx = {'train': np.sort(p[:n_tr]), 'val': np.sort(p[n_tr:n_tr + n_va]), 'test': np.sort(p[n_tr + n_va:])}
        D = {s: dict(X=X[i], L=L[i], y=y[i]) for s, i in idx.items()}
        assert len(set(idx['train']) | set(idx['val']) | set(idx['test'])) == n
        return 45, np.random.RandomState(2026).permutation(300), D, (402542, 86259, 86260)
    if variant == 'TB_chrono':                  # all Thunderbird windows in time order, plain 70/15/15
        meta = json.load(open(os.path.join(TB_DIR, 'tb_meta.json')))
        full = pd.read_pickle(os.path.join(TB_DIR, 'tb_windows_full.pkl')).sort_values('start_line_idx').reset_index(drop=True)
        n = len(full); n_tr, n_va = int(n * 0.70), int(n * 0.15)
        parts = {'train': full.iloc[:n_tr], 'val': full.iloc[n_tr:n_tr + n_va], 'test': full.iloc[n_tr + n_va:]}
        D = {}
        for s, d in parts.items():
            X, L = pack(d['template_seq'].values, 100); D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int))
        return int(meta['V']), np.random.RandomState(2026).permutation(100), D, (70000, 15000, 15000)

def census(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    ms = lambda s, i: np.sort(D[s]['X'][i, :D[s]['L'][i]]).tobytes()
    tr_ex = {ex('train', i) for i in range(len(D['train']['y']))}
    tr_ms = {ms('train', i) for i in range(len(D['train']['y']))}
    n = len(D['test']['y'])
    e = np.array([ex('test', i) in tr_ex for i in range(n)]); m = np.array([ms('test', i) in tr_ms for i in range(n)])
    return e, m

def subset_masks(D, ds, e_in, m_in):
    m = {'full': np.ones(len(D['test']['y']), bool), 'exact_novel': ~e_in, 'multiset_novel': ~m_in}
    if ds == 'HDFS':                                                     # early-stop (prefix) anomalies, as in Cell 4
        seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]
        pre = set()
        for b in {seq('train', i).tobytes() for i in np.where(D['train']['y'] == 0)[0]}:
            a = np.frombuffer(b, dtype=np.int64)
            for k in range(1, len(a)): pre.add(a[:k].tobytes())
        yt = D['test']['y']; an, nm = yt == 1, yt == 0
        tp = np.array([seq('test', i).tobytes() in pre for i in range(len(yt))])
        m.update({'prefix_anoms': nm | (an & tp), 'other_anoms': nm | (an & ~tp)})
    return m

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

def lm_arrays(X, L, V):
    pos = np.arange(X.shape[1])[None, :]
    valid = pos < L[:, None]
    inp = np.zeros_like(X); inp[:, 0] = V + 1; inp[:, 1:] = X[:, :-1]
    return np.where(valid, inp, 0), np.where(valid, X - 1, -100)

def lm_arrays_eos(X, L, V):
    n, T = X.shape
    pos = np.arange(T + 1)[None, :]
    inp = np.zeros((n, T + 1), np.int64); inp[:, 0] = V + 1; inp[:, 1:] = X
    inp = np.where(pos <= L[:, None], inp, 0)
    Xp = np.concatenate([X, np.zeros((n, 1), np.int64)], 1)
    tgt = np.where(pos < L[:, None], Xp - 1, np.where(pos == L[:, None], V, -100))
    return inp, tgt

def counts(X, L, V):
    F = np.zeros((len(L), V), dtype=np.float32)
    rows = np.repeat(np.arange(len(L)), L)
    cols = np.concatenate([X[i, :L[i]] for i in range(len(L))]) - 1
    np.add.at(F, (rows, cols), 1)
    return F

# ---------------------------- models and scoring (copied from Cells 3, 4, 7 and 8B) ----------------------------
class DeepLogLSTM(nn.Module):
    def __init__(self, V, n_out):
        super().__init__()
        self.emb = nn.Embedding(V + 2, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, n_out)
    def forward(self, x):
        o, _ = self.lstm(self.emb(x)); return self.fc(o)

class SupBiLSTM(nn.Module):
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

@torch.no_grad()
def lm_score_and_loss(model, inp, tgt, bs):
    model.eval()
    n = len(inp); scores = np.zeros(n, dtype=np.int32); lsum, cnt = 0.0, 0
    for b in range(0, n, bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1
        scores[b:b+bs] = torch.where(valid, rank, torch.zeros_like(rank)).max(1).values.cpu().numpy()
        lsum += nn.functional.cross_entropy(lg[valid], t[valid], reduction='sum').item(); cnt += int(valid.sum())
    return scores, lsum / cnt

@torch.no_grad()
def sup_scores(model, X, L, bs=1024):
    model.eval()
    out = np.zeros(len(X), dtype=np.float64)
    for b in range(0, len(X), bs):
        out[b:b+bs] = model(torch.from_numpy(X[b:b+bs]).to(dev), torch.from_numpy(L[b:b+bs]).to(dev)).float().cpu().numpy()
    return out

def tune_K(vs, yv, V):
    cA = np.bincount(vs[yv == 1], minlength=V + 2); cN = np.bincount(vs[yv == 0], minlength=V + 2)
    tA = np.cumsum(cA[::-1])[::-1]; tN = np.cumsum(cN[::-1])[::-1]
    Ks = np.arange(1, V + 1); tp, fp = tA[Ks + 1], tN[Ks + 1]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0); rec = tp / max(int(yv.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return int(Ks[i]), float(f1[i])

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

def write_rows(variant, ds, arch, cond, seed, ep, yt, masks, pred, ts, thr, vf1, vloss, tl, t0, vs=None):
    rows = []
    for sub, m in masks.items():
        r = {c: np.nan for c in COLS}
        r.update(dict(variant=variant, dataset=ds, arch=arch, condition=cond, seed=seed, epoch=ep, subset=sub,
                      **metrics(yt, pred, np.asarray(ts, float), m), thr=thr, val_f1=vf1, val_loss=vloss,
                      train_loss=tl, secs=time.time() - t0))
        rows.append(r)
    np.savez_compressed(os.path.join(PRED_DIR, f'SPLIT_{variant}_{arch}_{cond}_seed{seed}_ep{ep}.npz'),
                        val_scores=np.zeros(0, np.float32) if vs is None else np.asarray(vs, np.float32),
                        test_scores=np.asarray(ts, np.float32), thr=thr)
    pd.DataFrame(rows, columns=COLS).to_csv(RES_CSV, mode='a', header=not os.path.exists(RES_CSV), index=False)
    f = rows[0]
    print(f"  {variant:11s} {arch:13s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} R={f['recall']:.4f} "
          f"FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} AUPRC={f['auprc']:.4f} | exact-novel F1={rows[1]['f1']:.4f}  "
          f"({time.time()-t0:.0f}s)")
    return f

def run_lm(variant, ds, arch, cond, seed, V, C, D, masks):
    eos = arch == 'lstm_eos'; build = lm_arrays_eos if eos else lm_arrays; n_out = V + 1 if eos else V
    bs = 512 if V > 1000 else 2048
    nm = D['train']['y'] == 0
    tr_in, tr_tg = build(C['train'][nm], D['train']['L'][nm], V)
    va = build(C['val'], D['val']['L'], V); te = build(C['test'], D['test']['L'], V)
    Xin, Xtg = torch.from_numpy(tr_in).to(dev), torch.from_numpy(tr_tg).to(dev)
    torch.manual_seed(seed); np.random.seed(seed)
    model = DeepLogLSTM(V, n_out).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.CrossEntropyLoss(ignore_index=-100)
    gen = torch.Generator().manual_seed(seed); n = Xin.shape[0]; t0 = time.time()
    max_ep, eval_ep = EPOCHS[arch]; f = None
    for ep in range(1, max_ep + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xin[idx]).reshape(-1, n_out), Xtg[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if ep in eval_ep:
            vs, vloss = lm_score_and_loss(model, *va, bs); ts, _ = lm_score_and_loss(model, *te, bs)
            K, vf1 = tune_K(vs, D['val']['y'], n_out); pred = (ts > K).astype(int)
            f = write_rows(variant, ds, arch, cond, seed, ep, D['test']['y'], masks, pred, ts, K, vf1, vloss, tot / nb, t0, vs)
    del model, opt, Xin, Xtg; torch.cuda.empty_cache()
    return f

def run_sup(variant, ds, arch, cond, seed, V, C, D, masks):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SupBiLSTM(V).to(dev)
    ytr = D['train']['y']
    pos_weight = torch.tensor((ytr == 0).sum() / max(ytr.sum(), 1), dtype=torch.float32, device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight); opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xtr = torch.from_numpy(C['train']).to(dev); Ltr = torch.from_numpy(D['train']['L']).to(dev)
    Ytr = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    gen = torch.Generator().manual_seed(seed); n = len(ytr); t0 = time.time()
    max_ep, eval_ep = EPOCHS[arch]; f = None
    for ep in range(1, max_ep + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xtr[idx], Ltr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if ep in eval_ep:
            vs = sup_scores(model, C['val'], D['val']['L']); ts = sup_scores(model, C['test'], D['test']['L'])
            thr, vf1 = tune_threshold(vs, D['val']['y']); pred = (ts >= thr).astype(int)
            f = write_rows(variant, ds, arch, cond, seed, ep, D['test']['y'], masks, pred, ts, thr, vf1, np.nan, tot / nb, t0, vs)
    del model, opt, Xtr, Ltr, Ytr; torch.cuda.empty_cache()
    return f

# ---------------------------- restart safety ----------------------------
done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    fin = prev[prev['epoch'] == prev['arch'].map(LAST_EP)]
    n_sub = fin.groupby(KEY).subset.nunique()
    need = fin.groupby(KEY).dataset.first().map({'HDFS': 5, 'BGL': 3, 'TB': 3})
    done = set(n_sub[n_sub >= need].index)
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)        # drop half-finished runs
total = sum((len(a) * len(CONDITIONS) + 1) * len(SEEDS) for _, _, a in VARIANTS)
print(f"runs already complete: {len(done)} of {total}")

# ---------------------------- main loop ----------------------------
t_all = time.time()
for variant, ds, archs in VARIANTS:
    todo = [(a, c, s) for a in archs for c in CONDITIONS for s in SEEDS if (variant, a, c, s) not in done]
    rf_todo = [s for s in SEEDS if (variant, 'random_forest', 'counts', s) not in done]
    if not todo and not rf_todo:
        print(f"{variant}: all runs done"); continue
    t0 = time.time(); V, master, D, expect = load_split(variant)
    sizes = tuple(len(D[s]['y']) for s in ['train', 'val', 'test'])
    e_in, m_in = census(D); masks = subset_masks(D, ds, e_in, m_in)
    yt = D['test']['y']
    ok = (sizes == expect and all(D[s]['y'].sum() > 0 for s in D) and all(D[s]['L'].min() >= 1 for s in D)
          and int(max(D[s]['X'].max() for s in D)) <= V)
    print("=" * 120)
    print(f"{variant}: V={V}, (n, anomalous) train/val/test = {[(len(D[s]['y']), int(D[s]['y'].sum())) for s in ['train', 'val', 'test']]}"
          f" | loaded in {time.time()-t0:.0f}s | GATE sizes {expect}, anomalies in every split: {'PASS' if ok else 'FAIL'}")
    cen = dict(variant=variant, test_n=len(yt), test_anom=int(yt.sum()),
               anom_exact_in_train=float(e_in[yt == 1].mean()), anom_multiset_in_train=float(m_in[yt == 1].mean()),
               norm_exact_in_train=float(e_in[yt == 0].mean()), norm_multiset_in_train=float(m_in[yt == 0].mean()))
    print(f"  LEAKAGE CENSUS test windows already in train -- anomalous: exact {cen['anom_exact_in_train']:.4f}, multiset "
          f"{cen['anom_multiset_in_train']:.4f} | normal: exact {cen['norm_exact_in_train']:.4f}, multiset {cen['norm_multiset_in_train']:.4f}")
    c_old = pd.read_csv(CENSUS_CSV) if os.path.exists(CENSUS_CSV) else pd.DataFrame()
    pd.concat([c_old[c_old.variant != variant] if len(c_old) else c_old, pd.DataFrame([cen])]).to_csv(CENSUS_CSV, index=False)
    if not ok: raise SystemExit("STOP: split gate failed -- paste output back.")
    print("=" * 120)
    # random forest on counts (order-free reference, Cell 2 settings)
    if rf_todo:
        F = {s: counts(D[s]['X'], D[s]['L'], V) for s in ['train', 'test']}
        for seed in rf_todo:
            t1 = time.time()
            m = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced',
                                       random_state=seed, n_jobs=-1).fit(F['train'], D['train']['y'])
            write_rows(variant, ds, 'random_forest', 'counts', seed, 0, yt, masks, m.predict(F['test']),
                       m.predict_proba(F['test'])[:, 1], 0.5, np.nan, np.nan, np.nan, t1)
        del F, m
    for cond in CONDITIONS:
        jobs = [(a, s) for a, c, s in todo if c == cond]
        if not jobs: continue
        C = apply_condition(D, cond, master)
        chk = np.random.RandomState(0).choice(len(yt), min(200, len(yt)), replace=False)
        same = all(np.array_equal(np.sort(C['test'][i, :D['test']['L'][i]]), np.sort(D['test']['X'][i, :D['test']['L'][i]]))
                   and not C['test'][i, D['test']['L'][i]:].any() for i in chk)
        print(f"-- {variant} {cond}: runs to do {len(jobs)} | GATE same events per window, padding untouched: {'PASS' if same else 'FAIL'}")
        if not same: raise SystemExit("STOP: condition gate failed -- paste output back.")
        for arch, seed in jobs:
            f = (run_sup if arch == 'sup_bilstm' else run_lm)(variant, ds, arch, cond, seed, V, C, D, masks)
            if seed == SEEDS[0] and cond == 'semantic' and not (f['auroc'] > 0.6):
                raise SystemExit(f"STOP: {variant} {arch} semantic seed {seed} has test AUROC {f['auroc']:.3f} -- paste output back.")
        del C; torch.cuda.empty_cache()
    del D

# ---------------------------- summary ----------------------------
res = pd.read_csv(RES_CSV)
full = res[(res.subset == 'full') & (res.epoch == res.arch.map(LAST_EP))]
piv = full.pivot_table(index=['variant', 'arch'], columns='condition', values=['f1', 'auroc'], aggfunc='mean')
piv.columns = [f'{a}_{b}' for a, b in piv.columns]
piv = piv.join(full.groupby(['variant', 'arch']).seed.nunique().rename('seeds'))
print("\n" + "=" * 120)
print("SUMMARY — alternative splits, test F1 / AUROC at the last epoch, mean over 5 seeds (main-split results: Cells 2-8)")
print("=" * 120)
print(piv.round(4).to_string())
piv.to_csv(os.path.join(REV_DIR, 'R2_12_split_summary.csv'))
print("\nLEAKAGE CENSUS"); print(pd.read_csv(CENSUS_CSV).round(4).to_string(index=False))
print(f"\nTotal time {(time.time() - t_all) / 60:.1f} min")
