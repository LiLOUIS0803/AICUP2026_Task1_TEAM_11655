"""Transductive re-scoring experiments for v2: hubness correction and question-question evidence sharing.

python -m experiments.stylometry.both_transduct --checkpoints a.pt b.pt
"""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from .both_simulate import OUT, exp_score, methods, model_vectors, official_pools, official_tokens, scores, zscore
from .both_train import load
from .scale_data import read


def question_similarity(vectors_list, pool):
    """Mean over models of the cosine between question centroids [Q, Q], diagonal set to -inf."""
    total = 0
    for v in vectors_list:
        c = F.normalize(torch.stack([torch.as_tensor(v[q]).double().mean(0) for q in pool['questions']]), dim=-1)
        total = total+c@c.T
    qq = (total/len(vectors_list)).numpy()
    np.fill_diagonal(qq, -np.inf)
    return qq


def csls(s, beta, m=10):
    """Subtract beta times each candidate's mean of its top-m question scores (hub penalty)."""
    top = -np.sort(-s, axis=0)[:m].mean(0)
    return zscore(s-beta*top[None])


def share(s, qq, alpha, k=5, temp=.05):
    """Add alpha times a softmax(qq/temp)-weighted mix of the k most similar questions' z-scores."""
    idx = np.argsort(-qq, axis=1)[:, :k]
    w = np.take_along_axis(qq, idx, 1)/temp
    w = np.exp(w-w.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    # gate by absolute similarity so unrelated neighbours contribute little
    gate = 1/(1+np.exp(-(np.take_along_axis(qq, idx, 1)-qq[np.isfinite(qq)].mean())/qq[np.isfinite(qq)].std()*2))
    return s+alpha*np.einsum('qk,qkp->qp', w*gate, s[idx])


def variants(base, qq):
    out = {'base': base}
    for beta in (.25, .5, 1.):
        out[f'csls{beta}'] = csls(base, beta)
    for alpha in (.25, .5, 1.):
        for k in (1, 3, 5):
            out[f'share{alpha}_k{k}'] = share(base, qq, alpha, k)
            out[f'csls.5+share{alpha}_k{k}'] = share(csls(base, .5), qq, alpha, k)
    return out


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--config', default='experiments/stylometry/both.json')
    parser.add_argument('--method', default='knn1+centroid+hd0.25')
    parser.add_argument('--seeds', type=int, default=3)
    args = parser.parse_args()
    device = torch.device('cuda')
    local_tokens, _, local_pools, _, _ = load(read(args.config), device)
    local_np = local_tokens.cpu().numpy()
    off_tokens, player = official_tokens()
    pools = {f'local_{k}': v for k, v in local_pools.items()}
    for seed in range(args.seeds):
        pools.update(official_pools(player, seed))
    used = np.unique(np.concatenate([np.concatenate([np.ravel(c) for c in p['candidates']]+list(p['questions']))
                                     for p in local_pools.values()]))
    vecs = []
    for path in args.checkpoints:
        lv = np.zeros((len(local_np), 128), dtype=np.float32)
        lv[used] = model_vectors(path, local_np[used], device)
        vecs.append((lv, model_vectors(path, off_tokens, device)))
    table = {}
    for name, pool in pools.items():
        local = name.startswith('local')
        t = local_np if local else off_tokens
        vs = [v[0] if local else v[1] for v in vecs]
        per = [scores(v, t, pool) for v in vs]
        base = methods(per, per[0]['hd'])[args.method]
        for vname, s in variants(base, question_similarity(vs, pool)).items():
            table.setdefault(vname, {})[name] = exp_score(s, pool)
    rows = {}
    for vname, by in table.items():
        off = np.mean([v for p, v in by.items() if p.startswith('official')])
        rows[vname] = {'validation': by['local_validation'], 'final': by['local_final'], 'official': float(off)}
        print(f"{vname:24s} val {by['local_validation']:.4f} final {by['local_final']:.4f} official {off:.4f}", flush=True)
    (OUT/'transduct.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
