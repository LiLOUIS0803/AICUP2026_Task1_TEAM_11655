"""Scoring back-ends on fixed embeddings: within-class whitening (WCCN / LDA) fitted on each pool's labelled
candidate games, and candidate-side score normalisation. No retraining.

Base scorer: per model z(kNN1) + 2 z(centroid), summed over models, + 0.25 * models * HD log-likelihood.
Reports aligned-600 (overall and by query games) and the official-proxy mean.
python -m experiments.stylometry.both_backend --se-checkpoints a.pt b.pt ...
"""
import argparse
import json

import numpy as np
import scipy.linalg
import torch

from .both_review import merged_pool, score_by_size
from .both_semove import OUT as SEM
from .both_setrain import SEEncoder, embed_se, load_se, uses_late
from .both_simulate import official_pools, official_tokens, scores, zscore
from .both_train import load
from .scale_data import read


def class_stats(x, groups):
    mu = x.mean(0)
    means = np.stack([x[g].mean(0) for g in groups])
    within = np.concatenate([x[g]-x[g].mean(0) for g in groups])
    sw = within.T@within/(len(within)-len(groups))
    sb = np.cov((means-mu).T)
    return mu, sw, sb


def shrink(s, alpha):
    return (1-alpha)*s+alpha*np.trace(s)/len(s)*np.eye(len(s))


def normalise(x):
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def wccn(v, pool, alpha):
    """Whiten the within-candidate covariance estimated from this pool's candidate games."""
    groups = [np.asarray(c) for c in pool['candidates']]
    rows = np.unique(np.concatenate(groups+list(pool['questions'])))
    local = {int(r): i for i, r in enumerate(rows)}
    x = v[rows].astype(np.float64)
    mu, sw, _ = class_stats(x, [[local[int(i)] for i in g] for g in groups])
    w, u = np.linalg.eigh(shrink(sw, alpha))
    out = v.copy()
    out[rows] = normalise((x-mu)@(u/np.sqrt(w))@u.T)
    return out


def lda(v, pool, alpha, dims):
    groups = [np.asarray(c) for c in pool['candidates']]
    rows = np.unique(np.concatenate(groups+list(pool['questions'])))
    local = {int(r): i for i, r in enumerate(rows)}
    x = v[rows].astype(np.float64)
    mu, sw, sb = class_stats(x, [[local[int(i)] for i in g] for g in groups])
    _, vec = scipy.linalg.eigh(sb, shrink(sw, alpha))  # ascending; columns are sw-orthonormal
    out = np.zeros((len(v), dims), np.float32)
    out[rows] = normalise((x-mu)@vec[:, -dims:])
    return out


def base_score(per, wc=2.):
    hd = per[0]['hd']
    return (sum(zscore(p['knn1']) for p in per)+wc*sum(zscore(p['centroid']) for p in per)+.25*len(per)*hd)


def col_norm(s, top=None):
    """Candidate-side normalisation over the pool's questions (all, or each candidate's top-k scores)."""
    z = zscore(s)
    if top:
        part = -np.sort(-z, axis=0)[:top]
        return z-part.mean(0, keepdims=True)
    return (z-z.mean(0, keepdims=True))/z.std(0, keepdims=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--se-checkpoints', nargs='+', required=True)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--out', default='experiments/stylometry/results/both2/backend.json')
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read('experiments/stylometry/both2.json')
    tokens, _, pools, _, _ = load(config, device)
    tok = tokens.cpu().numpy()
    index = np.load(SEM/'local_index.npy')
    off_tok, player = official_tokens(out=config['output_dir'], decisions=config['max_decisions'])
    sets = {'aligned600': (merged_pool(pools), 'local')}
    for seed in range(args.seeds):
        for name, p in official_pools(player, seed).items():
            sets[name] = (p, 'official')
    vec = {'local': [], 'official': []}
    for path in args.se_checkpoints:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
        m.load_state_dict(ck['model']); spec = uses_late(ck)
        lv = np.zeros((len(tok), 128), np.float32)
        lv[index] = embed_se(m, tokens[torch.as_tensor(index, device=device)], load_se('local', device, spec))
        vec['local'].append(lv)
        vec['official'].append(embed_se(m, torch.as_tensor(off_tok, device=device), load_se('official', device, spec)))
        del m; torch.cuda.empty_cache()
    report = {}
    for set_name, (pool, kind) in sets.items():
        t = tok if kind == 'local' else off_tok
        variants = {}
        raw = [scores(v, t, pool) for v in vec[kind]]
        variants['base'] = base_score(raw)
        variants['base+colz'] = zscore(variants['base'])+col_norm(variants['base'])
        for k in (20, 50):
            variants[f'base+coltop{k}'] = col_norm(variants['base'], k)
        for alpha in (.1, .3, .6):
            per = [scores(wccn(v, pool, alpha), t, pool) for v in vec[kind]]
            variants[f'wccn{alpha}'] = base_score(per)
            variants[f'wccn{alpha} c1'] = base_score(per, 1.)
            if alpha == .3:
                variants['wccn.3+raw'] = zscore(variants['wccn0.3'])+zscore(variants['base'])
                variants['wccn.3+coltop20'] = col_norm(variants['wccn0.3'], 20)
        for dims in (48, 96):
            per = [scores(lda(v, pool, .3, dims), t, pool) for v in vec[kind]]
            variants[f'lda{dims}'] = base_score(per)
        for name, sim in variants.items():
            report.setdefault(name, {})[set_name] = score_by_size(sim, pool)
        print('done', set_name, flush=True)
    print('\n== back-ends (aligned600 overall | by query games 1/2/3/5 | official proxy mean)')
    for name, d in report.items():
        tot, by = d['aligned600']
        off = float(np.mean([v[0] for k, v in d.items() if k.startswith('official')]))
        print(f"{name:18s} {tot:.4f} | " + ' '.join(f'{by[k]:.3f}' for k in sorted(by)) + f" | {off:.4f}")
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == '__main__':
    main()
