# Exported verbatim from JournalLogOrder_R2.ipynb, notebook cell 11 of 28 (run order = file-name order).
# Written for Google Colab with Google Drive; see README.md for paths, run order and runtimes.
# ================================================================================
# R2 CELL 5 — Part 0 (CPU, ~1 min): HDFS false-positive census by ORDERING NOVELTY.
#             Tests why per-session shuffling beats semantic order once EOS is modelled:
#             do semantic-order models raise false alarms on normal sessions that show a
#             known event multiset in a NEW order?
#           Part 1 (GPU): self-attention arm (paper architecture), full logging, restart-safe.
#             Run order (most important first, so a stop late in the cell loses least):
#               1. HDFS semantic no-EOS seed 42 (reproduction gate vs submitted paper)
#               2. HDFS + EOS : semantic | shuffled_fixed | shuffled_session  x 15 seeds
#               3. BGL        : semantic | shuffled_fixed | shuffled_session  x 15 seeds
#               4. HDFS no-EOS: remaining semantic seeds, shuffled_fixed, shuffled_session
#             20 epochs, evaluated at epoch 5 and 20, same seeds/permutations as Cell 3.
# ================================================================================
from google.colab import drive
drive.mount('/content/drive')

import os, time, pickle, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score
warnings.filterwarnings('ignore', message='.*enable_nested_tensor.*')

assert torch.cuda.is_available(), "No GPU -- connect the L4 runtime before running this cell."
dev = torch.device('cuda')
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| numpy", np.__version__)

ROOT = '/content/drive/MyDrive/Research/LogOrderAblation'
PROCESSED_DIR = os.path.join(ROOT, 'For Journal', 'data', 'processed')
REV_DIR = os.path.join(ROOT, 'For Journal', 'revision_R2')
PRED_DIR = os.path.join(REV_DIR, 'neural_preds'); os.makedirs(PRED_DIR, exist_ok=True)
CKPT_DIR = os.path.join(REV_DIR, 'neural_ckpt'); os.makedirs(CKPT_DIR, exist_ok=True)
RES_CSV = os.path.join(REV_DIR, 'R2_05_attn_results.csv')
EP_CSV = os.path.join(REV_DIR, 'R2_05_attn_epoch_log.csv')
SEEDS = [42, 123, 2026, 5, 7, 11, 55, 77, 88, 100, 200, 300, 500, 700, 999]
CONDITIONS = ['semantic', 'shuffled_fixed', 'shuffled_session']
EVAL_EPOCHS, MAX_EPOCHS, BATCH, LR = (5, 20), 20, 512, 1e-3
PER_SESSION_SEED = 2027
COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'subset', 'n', 'n_anom', 'precision', 'recall', 'f1',
        'fpr', 'fp', 'auroc', 'auprc', 'K', 'val_f1', 'val_loss', 'train_loss', 'secs']
EP_COLS = ['dataset', 'arch', 'condition', 'seed', 'epoch', 'train_loss', 'val_loss']
KEY = ['dataset', 'arch', 'condition', 'seed']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', None)

# ---------------------------- data helpers (identical to Cells 3-4) ----------------------------
def load_hdfs():
    with open(os.path.join(PROCESSED_DIR, 'representations.pkl'), 'rb') as f:
        pk = pickle.load(f)
    D = {}
    for s in ['train', 'val', 'test']:
        r = pk['representations'][s]
        D[s] = dict(X=r['ordered'].astype(np.int64), L=r['seq_lengths'].astype(np.int64),
                    y=np.asarray(r['labels']).astype(int), freq=r['freq'].astype(np.float32))
    return 45, np.asarray(pk['master_permutation']), D

def load_bgl():
    parts = [pd.read_pickle(os.path.join(PROCESSED_DIR, f'bgl_sessions_{s}.pkl')) for s in ['train', 'val', 'test']]
    w = pd.concat(parts, ignore_index=True).sort_values('start_line_idx').reset_index(drop=True)
    w['chunk'] = pd.cut(w.index, bins=10, labels=False)
    D = {}
    for s, ch in {'train': (0, 2, 3, 4, 5, 6, 9), 'val': (1,), 'test': (7, 8)}.items():
        d = w[w['chunk'].isin(ch)].reset_index(drop=True)
        n = len(d); X = np.zeros((n, 100), dtype=np.int64); L = np.zeros(n, dtype=np.int64)
        for i, q in enumerate(d['template_seq'].values):
            a = np.asarray(q[:100], dtype=np.int64); X[i, :len(a)] = a; L[i] = len(a)
        freq = np.stack([np.bincount(X[i, :L[i]] - 1, minlength=527) for i in range(n)]).astype(np.float32)
        D[s] = dict(X=X, L=L, y=d['label_binary'].values.astype(int), freq=freq)
    assert tuple(len(D[s]['y']) for s in ['train', 'val', 'test']) == (33236, 4748, 9496)
    return 527, np.random.RandomState(2026).permutation(100), D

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

def lm_arrays(X, L, V):                          # Cell 3 (no EOS)
    pos = np.arange(X.shape[1])[None, :]
    valid = pos < L[:, None]
    inp = np.zeros_like(X); inp[:, 0] = V + 1; inp[:, 1:] = X[:, :-1]
    return np.where(valid, inp, 0), np.where(valid, X - 1, -100)

def lm_arrays_eos(X, L, V):                      # Cell 4 (EOS target = class V)
    n, T = X.shape
    pos = np.arange(T + 1)[None, :]
    inp = np.zeros((n, T + 1), np.int64); inp[:, 0] = V + 1; inp[:, 1:] = X
    inp = np.where(pos <= L[:, None], inp, 0)
    Xp = np.concatenate([X, np.zeros((n, 1), np.int64)], 1)
    tgt = np.where(pos < L[:, None], Xp - 1, np.where(pos == L[:, None], V, -100))
    return inp, tgt

def novelty_masks(D):
    ex = lambda s, i: D[s]['X'][i, :D[s]['L'][i]].tobytes()
    tr_exact = set(ex('train', i) for i in range(len(D['train']['y'])))
    tr_multi = set(x.tobytes() for x in D['train']['freq'])
    n = len(D['test']['y'])
    return {'full': np.ones(n, bool),
            'exact_novel': np.array([ex('test', i) not in tr_exact for i in range(n)]),
            'multiset_novel': np.array([x.tobytes() not in tr_multi for x in D['test']['freq']])}

def prefix_masks(D):                              # Cell 4 definition of early-stop anomalies
    seq = lambda s, i: D[s]['X'][i, :D[s]['L'][i]]
    uniq = {seq('train', i).tobytes() for i in np.where(D['train']['y'] == 0)[0]}
    pre = set()
    for b in uniq:
        a = np.frombuffer(b, dtype=np.int64)
        for k in range(1, len(a)): pre.add(a[:k].tobytes())
    yt = D['test']['y']; an, nm = yt == 1, yt == 0
    tp = np.array([seq('test', i).tobytes() in pre for i in range(len(yt))])
    return {'prefix_anoms': nm | (an & tp), 'other_anoms': nm | (an & ~tp)}

def tune_K(vs, yv, V):
    cA = np.bincount(vs[yv == 1], minlength=V + 2); cN = np.bincount(vs[yv == 0], minlength=V + 2)
    tA = np.cumsum(cA[::-1])[::-1]; tN = np.cumsum(cN[::-1])[::-1]
    Ks = np.arange(1, V + 1); tp, fp = tA[Ks + 1], tN[Ks + 1]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0); rec = tp / max(int(yv.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    i = int(np.argmax(f1)); return int(Ks[i]), float(f1[i])

def metrics(y, pred, score, mask):
    y, pred, score = y[mask], pred[mask], score[mask]
    n_anom, n_norm = int(y.sum()), int((y == 0).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    if n_anom > 0:
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    else:
        p = r = f1 = np.nan
    both = n_anom > 0 and n_norm > 0
    return dict(n=int(mask.sum()), n_anom=n_anom, precision=p, recall=r, f1=f1,
                fpr=fp / n_norm if n_norm else np.nan, fp=fp,
                auroc=roc_auc_score(y, score) if both else np.nan,
                auprc=average_precision_score(y, score) if both else np.nan)

def append_csv(path, rows, cols):
    pd.DataFrame(rows, columns=cols).to_csv(path, mode='a', header=not os.path.exists(path), index=False)

# ================================================================================
# PART 0 — HDFS false positives by ordering novelty (uses saved Cell-3 and Cell-4 scores)
# ================================================================================
t0 = time.time()
V_H, master_H, DH = load_hdfs()
seqH = lambda s, i: DH[s]['X'][i, :DH[s]['L'][i]]
print("\n" + "=" * 120); print("PART 0 — HDFS ordering-novelty census (normal sessions)"); print("=" * 120)
orders = defaultdict(set)
for i in np.where(DH['train']['y'] == 0)[0]:
    q = seqH('train', i); orders[np.sort(q).tobytes()].add(q.tobytes())
n_ms = len(orders); multi = sum(len(v) > 1 for v in orders.values())
tr_ms = np.array([len(orders[np.sort(seqH('train', i)).tobytes()]) > 1 for i in np.where(DH['train']['y'] == 0)[0]])
print(f"  normal TRAIN: {n_ms:,} distinct event multisets; {multi:,} ({multi / n_ms:.4f}) occur in >1 order; "
      f"{tr_ms.mean():.4f} of normal training sessions have a multiset seen in >1 order "
      f"(max orders for one multiset: {max(len(v) for v in orders.values())})")
yt = DH['test']['y']; nm = yt == 0
seen_exact = set().union(*orders.values())
cat = np.empty(len(yt), dtype=object)
for i in range(len(yt)):
    q = seqH('test', i); b, m = q.tobytes(), np.sort(q).tobytes()
    cat[i] = 'seen_exact' if b in seen_exact else ('known_multiset_new_order' if m in orders else 'new_multiset')
CATS = ['seen_exact', 'known_multiset_new_order', 'new_multiset']
for c in CATS:
    print(f"  TEST normals in {c:25s}: {int(((cat == c) & nm).sum()):>6,} | TEST anomalies: {int(((cat == c) & ~nm).sum()):>5,}")
rows = []
for arch, tag in [('lstm', 'HDFS_lstm_'), ('lstm_eos', 'HDFS_lstm_eos_')]:
    for cond in CONDITIONS:
        for ep in (5, 20):                              # epochs saved by Cells 3 and 4
            for s in SEEDS:
                f = os.path.join(PRED_DIR, f'{tag}{cond}_seed{s}_ep{ep}.npz')
                if not os.path.exists(f): continue
                z = np.load(f); pred = (z['test_scores'].astype(int) > int(z['K']))
                fp_all = int((pred & nm).sum())
                r = dict(arch=arch, condition=cond, epoch=ep, seed=s, fp_total=fp_all)
                for c in CATS:
                    m = nm & (cat == c)
                    r[f'fpr_{c}'] = pred[m].mean() if m.any() else np.nan
                    r[f'share_fp_{c}'] = (pred & m).sum() / fp_all if fp_all else np.nan
                rows.append(r)
fpc = pd.DataFrame(rows)
assert len(fpc) == 180, f"expected 180 saved Cell-3/4 HDFS LSTM runs, found {len(fpc)} -- paste output back"
fpc.to_csv(os.path.join(REV_DIR, 'R2_05_fp_by_ordering_novelty.csv'), index=False)
print("\n  False-positive rate on normal test sessions by category (mean over seeds):")
print(fpc.groupby(['arch', 'condition', 'epoch']).agg(
    runs=('seed', 'nunique'), fp_total=('fp_total', 'mean'),
    **{f'fpr_{c}': (f'fpr_{c}', 'mean') for c in CATS},
    **{f'share_{c}': (f'share_fp_{c}', 'mean') for c in CATS}).reset_index().round(4).to_string(index=False))
print(f"  Part 0 finished in {time.time() - t0:.0f}s")

# ================================================================================
# PART 1 — self-attention arm (architecture copied from the verified JournalLogOrder cells 92/94/95)
# ================================================================================
class CausalSelfAttentionLogModel(nn.Module):
    def __init__(self, vocab_size_input, embed_dim, hidden_dim, num_classes, max_len,
                 pad_idx=0, n_heads=2, n_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size_input, embed_dim, padding_idx=pad_idx)
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
        self.input_proj = nn.Linear(embed_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 2,
            batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, x):
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        emb = self.embedding(x) + self.pos_embedding(positions)
        h = self.input_proj(emb)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
        out = self.transformer(h, mask=causal_mask)
        return self.fc(out)

@torch.no_grad()
def score_and_loss(model, inp, tgt, bs=1024):
    model.eval()
    n = len(inp); scores = np.zeros(n, dtype=np.int32); lsum, cnt = 0.0, 0
    for b in range(0, n, bs):
        x = torch.from_numpy(inp[b:b+bs]).to(dev); t = torch.from_numpy(tgt[b:b+bs]).to(dev)
        lg = model(x); valid = t != -100
        true_logit = lg.gather(-1, t.clamp(min=0).unsqueeze(-1))
        rank = (lg > true_logit).sum(-1) + 1
        rank = torch.where(valid, rank, torch.zeros_like(rank))
        scores[b:b+bs] = rank.max(1).values.cpu().numpy()
        lsum += nn.functional.cross_entropy(lg[valid], t[valid], reduction='sum').item(); cnt += int(valid.sum())
    return scores, lsum / cnt

# reproduction gates = submitted paper's 15-seed attention range +/- 0.05 (paper ran on T4; this is L4)
GATES = {('HDFS', 'attn', 'semantic', 5): (0.42, 0.76),     # paper HDFS semantic 15 seeds: 0.4692-0.7103
         ('BGL', 'attn', 'semantic', 20): (0.22, 0.85)}     # paper BGL semantic 15 seeds: 0.2651-0.8013

done = set()
if os.path.exists(RES_CSV):
    prev = pd.read_csv(RES_CSV)
    done = set(map(tuple, prev.loc[prev['epoch'] == max(EVAL_EPOCHS), KEY].values))
    prev[prev[KEY].apply(tuple, axis=1).isin(done)].to_csv(RES_CSV, index=False)
if os.path.exists(EP_CSV):
    e = pd.read_csv(EP_CSV)
    e[e[KEY].apply(tuple, axis=1).isin(done)].to_csv(EP_CSV, index=False)
print("\n" + "=" * 120)
print(f"PART 1 — self-attention arm | runs already complete: {len(done)}")
print("=" * 120)

def run_one(dataset, arch, cond, seed, V, n_out, T, Xin, Xtg, va, te, yv, yt, masks):
    torch.manual_seed(seed); np.random.seed(seed)
    model = CausalSelfAttentionLogModel(V + 2, 16, 64, n_out, T).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    gen = torch.Generator().manual_seed(seed)
    n = Xin.shape[0]; t0 = time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train(); perm = torch.randperm(n, generator=gen); tot, nb = 0.0, 0
        for b in range(0, n, BATCH):
            idx = perm[b:b+BATCH].to(dev)
            loss = crit(model(Xin[idx]).reshape(-1, n_out), Xtg[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        ep_row = dict(dataset=dataset, arch=arch, condition=cond, seed=seed, epoch=ep, train_loss=tot / nb, val_loss=np.nan)
        if ep in EVAL_EPOCHS:
            vs, vloss = score_and_loss(model, *va); ts, _ = score_and_loss(model, *te)
            K, vf1 = tune_K(vs, yv, n_out); pred = (ts > K).astype(int)
            ep_row['val_loss'] = vloss
            rows = []
            for sub, m in masks.items():
                r = {c: np.nan for c in COLS}
                r.update(dict(dataset=dataset, arch=arch, condition=cond, seed=seed, epoch=ep, subset=sub,
                              **metrics(yt, pred, ts.astype(float), m), K=K, val_f1=vf1, val_loss=vloss,
                              train_loss=tot / nb, secs=time.time() - t0))
                rows.append(r)
            append_csv(RES_CSV, rows, COLS)
            np.savez_compressed(os.path.join(PRED_DIR, f'{dataset}_{arch}_{cond}_seed{seed}_ep{ep}.npz'),
                                val_scores=vs.astype(np.int16), test_scores=ts.astype(np.int16), K=K)
            torch.save(model.state_dict(), os.path.join(CKPT_DIR, f'{dataset}_{arch}_{cond}_seed{seed}_ep{ep}.pt'))
            f, nv = rows[0], rows[1]
            extra = (f" | recall prefix/other={rows[3]['recall']:.3f}/{rows[4]['recall']:.3f}" if dataset == 'HDFS' else "")
            print(f"  {dataset:4s} {arch:8s} {cond:16s} seed {seed:>4} ep{ep:>2}: F1={f['f1']:.4f} P={f['precision']:.4f} "
                  f"R={f['recall']:.4f} FPR={f['fpr']:.5f} AUROC={f['auroc']:.4f} K={K} val_loss={vloss:.4f}{extra} | "
                  f"exact-novel F1={nv['f1']:.4f}  ({time.time()-t0:.0f}s)")
            gate = GATES.get((dataset, arch, cond, ep))
            if seed == 42 and gate:
                ok = gate[0] <= f['f1'] <= gate[1]
                print(f"    GATE {dataset} {arch} {cond} seed 42 ep{ep}: F1 in [{gate[0]}, {gate[1]}]: {'PASS' if ok else 'FAIL'}")
                if not ok: raise SystemExit("STOP: reproduction gate failed -- paste output back.")
        append_csv(EP_CSV, [ep_row], EP_COLS)
    del model, opt; torch.cuda.empty_cache()

QUEUE = ([('HDFS', 'attn', 'semantic', [42])] +
         [('HDFS', 'attn_eos', c, SEEDS) for c in CONDITIONS] +
         [('BGL', 'attn', c, SEEDS) for c in CONDITIONS] +
         [('HDFS', 'attn', 'semantic', SEEDS)] +
         [('HDFS', 'attn', c, SEEDS) for c in ['shuffled_fixed', 'shuffled_session']])

cache = {}
def get_data(dataset):
    if dataset not in cache:
        cache.clear(); torch.cuda.empty_cache()
        if dataset == 'HDFS':
            V, master, D = V_H, master_H, DH
            masks = novelty_masks(D); masks.update(prefix_masks(D))
        else:
            V, master, D = load_bgl(); masks = novelty_masks(D)
        cache[dataset] = (V, master, D, masks)
    return cache[dataset]

for dataset, arch, cond, seeds in QUEUE:
    todo = [s for s in seeds if (dataset, arch, cond, s) not in done]
    if not todo: continue
    V, master, D, masks = get_data(dataset)
    eos = arch.endswith('_eos')
    build = lm_arrays_eos if eos else lm_arrays
    C = apply_condition(D, cond, master)
    nmask = D['train']['y'] == 0
    tr_in, tr_tg = build(C['train'][nmask], D['train']['L'][nmask], V)
    va = build(C['val'], D['val']['L'], V); te = build(C['test'], D['test']['L'], V)
    T = tr_in.shape[1]; n_out = V + 1 if eos else V
    Xin, Xtg = torch.from_numpy(tr_in).to(dev), torch.from_numpy(tr_tg).to(dev)
    print(f"-- {dataset} {arch} {cond}: train(normal-only)={tr_in.shape}, classes={n_out}, seeds to run={len(todo)}")
    for seed in todo:
        run_one(dataset, arch, cond, seed, V, n_out, T, Xin, Xtg, va, te, D['val']['y'], D['test']['y'], masks)
        done.add((dataset, arch, cond, seed))
    del Xin, Xtg, C, tr_in, tr_tg; torch.cuda.empty_cache()

# ================================================================================
# SUMMARY
# ================================================================================
res = pd.read_csv(RES_CSV)
summ = (res.groupby(['dataset', 'arch', 'condition', 'epoch', 'subset'])
           .agg(runs=('seed', 'nunique'), n_anom=('n_anom', 'first'), f1_mean=('f1', 'mean'), f1_sd=('f1', 'std'),
                precision=('precision', 'mean'), recall=('recall', 'mean'), fpr=('fpr', 'mean'),
                auroc=('auroc', 'mean'), auprc=('auprc', 'mean'), val_loss=('val_loss', 'mean'))
           .reset_index())
summ = summ[summ.subset.isin(['full', 'exact_novel', 'prefix_anoms', 'other_anoms'])]
print("\n" + "=" * 120); print("SUMMARY — self-attention arm (mean over seeds)"); print("=" * 120)
print(summ.round(4).to_string(index=False))
summ.to_csv(os.path.join(REV_DIR, 'R2_05_attn_summary.csv'), index=False)
