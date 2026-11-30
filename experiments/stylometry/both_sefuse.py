"""Fuse SE-infinity game features with the embedding similarity for v2 retrieval.

Two extra per question x candidate signals from experiments.stylometry.both_se features:
- quality: Gaussian log-likelihood of the question's mean per-game summary (means/stds of log p(played), rank,
  entropy, strength score, value) under the candidate's 10-game mean, with within-player variance pooled over
  the pool's candidates (candidate labels only; question games are never used for fitting);
- trunk: centred cosine of mean pooled trunk vectors, centroid and kNN1.
Weights are chosen on local validation; local final and the official proxy are reported for the chosen weights.
python -m experiments.stylometry.both_sefuse --checkpoints a.pt b.pt
"""
import argparse
import itertools
import json

import numpy as np
import torch

from .both_simulate import exp_score, methods, model_vectors, official_pools, official_tokens, scores, zscore
from .both_se import OUT as SE
from .both_train import load
from .scale_data import read


def summaries(path, rich=False):
    with np.load(path) as a:
        s, trunk = a['scalars'], a['trunk']
    with np.errstate(all='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore')
        top1 = (s[:, :, 1] == 0).sum(1, keepdims=True)/np.isfinite(s[:, :, 1]).sum(1, keepdims=True)
        parts = [np.nanmean(s, 1), np.nanstd(s, 1), np.nanmean(s[:, :32], 1), top1]
        if rich:
            parts += [np.nanmean(s[:, 32:64], 1), np.nanmean(s[:, 64:], 1),
                      *np.nanpercentile(s[:, :, :4], [25, 50, 75], axis=1),
                      (s[:, :, 1] <= np.log1p(2)).sum(1, keepdims=True)/np.isfinite(s[:, :, 1]).sum(1, keepdims=True),
                      (s[:, :, 0] < np.log(.01)).sum(1, keepdims=True)/np.isfinite(s[:, :, 0]).sum(1, keepdims=True)]
        feats = np.concatenate(parts, 1)
    return np.nan_to_num(feats), trunk


def quality(feats, pool):
    """Question x candidate Gaussian log-likelihood with pooled within-candidate variance."""
    cand = [feats[np.asarray(c)] for c in pool['candidates']]
    allc = np.concatenate(cand)
    mu_all, sd_all = allc.mean(0), allc.std(0)+1e-6
    cand = [(c-mu_all)/sd_all for c in cand]
    within = np.mean(np.concatenate([c-c.mean(0) for c in cand])**2, 0)+1e-6
    means = np.stack([c.mean(0) for c in cand]); n_c = np.asarray([len(c) for c in cand])[:, None]
    out = []
    for q in pool['questions']:
        x = ((feats[q]-mu_all)/sd_all).mean(0)
        var = within/len(q)+within/n_c
        out.append(-0.5*(((x-means)**2/var)+np.log(var)).sum(1))
    return np.stack(out)


def trunk_sims(trunk, pool):
    cidx = np.concatenate([np.asarray(c) for c in pool['candidates']])
    mu = trunk[cidx].mean(0)
    v = trunk-mu
    v = v/(np.linalg.norm(v, axis=1, keepdims=True)+1e-8)
    centers = np.stack([v[np.asarray(c)].mean(0) for c in pool['candidates']])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    starts = np.cumsum([0]+[len(c) for c in pool['candidates']])[:-1]
    flat = v[cidx]
    cent, knn = [], []
    for q in pool['questions']:
        qc = v[q].mean(0); qc /= np.linalg.norm(qc)
        cent.append(centers@qc)
        knn.append(np.maximum.reduceat(v[q]@flat.T, starts, axis=1).mean(0))
    return np.stack(cent), np.stack(knn)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--config', default='experiments/stylometry/both2.json')
    parser.add_argument('--method', default='knn1+centroid+hd0.25')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--se-checkpoints', nargs='*', default=[], help='both_setrain checkpoints (per-move SE input)')
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read(args.config)
    tokens, _, local_pools, _, _ = load(config, device)
    tok = tokens.cpu().numpy()
    off_tok, player = official_tokens(out=config['output_dir'], decisions=config['max_decisions'])
    # SE features in token index space
    lf, lt = summaries(SE/'local.npz')
    lr, _ = summaries(SE/'local.npz', rich=True)
    index = np.load(SE/'local_index.npy')
    local_feats = np.zeros((len(tok), lf.shape[1]), np.float32); local_feats[index] = lf
    local_rich = np.zeros((len(tok), lr.shape[1]), np.float32); local_rich[index] = lr
    local_trunk = np.zeros((len(tok), 256), np.float32); local_trunk[index] = lt
    off_feats, off_trunk = summaries(SE/'official.npz')
    off_rich, _ = summaries(SE/'official.npz', rich=True)
    pools = {f'local_{k}': v for k, v in local_pools.items()}
    for seed in range(args.seeds):
        pools.update(official_pools(player, seed))
    vecs = []
    for path in args.checkpoints:
        lv = np.zeros((len(tok), 128), np.float32)
        lv[index] = model_vectors(path, tok[index], device)
        vecs.append((lv, model_vectors(path, off_tok, device)))
    se_vecs = []
    if args.se_checkpoints:
        from .both_semove import OUT as SEM
        from .both_setrain import SEEncoder, embed_se, load_se, uses_late
        assert (np.load(SEM/'local_index.npy') == index).all()
        cache = {}

        def se_of(name, late):
            if (name, late) not in cache:
                cache[name, late] = load_se(name, device, late)
            return cache[name, late]
        off_t = torch.as_tensor(off_tok, device=device)
        for path in args.se_checkpoints:
            ck = torch.load(path, map_location='cpu', weights_only=False)
            m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
            m.load_state_dict(ck['model'])
            lv = np.zeros((len(tok), 128), np.float32)
            late = uses_late(ck)
            lv[index] = embed_se(m, tokens[torch.as_tensor(index, device=device)], se_of('local', late))
            se_vecs.append((lv, embed_se(m, off_t, se_of('official', late))))
        del cache; torch.cuda.empty_cache()
    signals = {}
    for name, pool in pools.items():
        local = name.startswith('local')
        t = tok if local else off_tok
        per = [scores(v[0] if local else v[1], t, pool) for v in vecs]
        sper = [scores(v[0] if local else v[1], t, pool) for v in se_vecs]
        base = methods(per, per[0]['hd'])[args.method]
        extra = {}
        if sper:
            extra = {'se_only': zscore(methods(sper, per[0]['hd'])[args.method]),
                     'old+se': zscore(methods(per+sper, per[0]['hd'])[args.method])}
        feats, trunk = (local_feats, local_trunk) if local else (off_feats, off_trunk)
        rich = local_rich if local else off_rich
        cent, knn = trunk_sims(trunk, pool)
        signals[name] = {'base': zscore(base), 'quality': zscore(quality(feats, pool)),
                         'rich': zscore(quality(rich, pool)),
                         'tcent': zscore(cent), 'tknn': zscore(knn), **extra}
        print(name, {k: round(exp_score(v, pool), 4) for k, v in signals[name].items()}, flush=True)
    rows = []
    bases = ['base']+(['se_only', 'old+se'] if se_vecs else [])
    for b, wq, wc, wk in itertools.product(bases, [0, .5, .75, 1, 1.25, 1.5, 2],
                                           [0, .1, .2, .35, .5], [0, .1]):
        r = {'q': b, 'wq': wq, 'wc': wc, 'wk': wk}
        for name, pool in pools.items():
            s = signals[name]
            r[name] = exp_score(s[b]+wq*s['quality']+wc*s['tcent']+wk*s['tknn'], pool)
        r['official'] = float(np.mean([v for k, v in r.items() if k.startswith('official')]))
        rows.append(r)
    rows.sort(key=lambda r: -r['local_validation'])
    show = lambda r: (f"{r['q']} wq {r['wq']} wc {r['wc']} wk {r['wk']} | val {r['local_validation']:.4f} "
                      f"final {r['local_final']:.4f} official {r['official']:.4f}")
    for r in rows:
        if r['wq'] == r['wc'] == r['wk'] == 0 or (r['wq'], r['wc'], r['wk']) == (1, .35, 0):
            print('ref   ', show(r))
    for r in rows[:10]:
        print('top-val', show(r))
    for r in sorted(rows, key=lambda r: -r['official'])[:5]:
        print('top-off', show(r))
    (SE.parent/'sefuse.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
