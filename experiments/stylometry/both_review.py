"""Review checks for the v2 scorer, without retraining.

1. Aligned pool: validation (200) + final (400) held-out players merged into one 600-candidate pool with
   10 support games each and disjoint 1-5 game queries -- the official condition.
2. Aggregation variants (max / top-2 / log-mean-exp, centroid weight, HD on/off), by query size.
3. Leave-one-model-out on the current scorer.
4. Model-input duplicates between training games and held-out games (first 64 own actions).
Official proxy (answer player keeps 5-9 games) is reported alongside for reference.
python -m experiments.stylometry.both_review --se-checkpoints a.pt ...
"""
import argparse
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from .both_semove import OUT as SEM
from .both_setrain import SEEncoder, embed_se, load_se, uses_late
from .both_simulate import official_pools, official_tokens, scores, zscore
from .both_train import load
from .scale_data import read


def merged_pool(pools):
    a, b = pools['validation'], pools['final']
    return {'ids': np.concatenate([a['ids'], b['ids']]),
            'candidates': np.concatenate([a['candidates'], b['candidates']]),
            'questions': list(a['questions'])+list(b['questions']),
            'answers': np.concatenate([a['answers'], b['answers']+len(a['ids'])])}


def lme(vectors, pool, tau):
    """Mean over query games of (1/tau) log mean_g exp(tau cos(q, c_g)) per candidate."""
    cands = [np.asarray(c) for c in pool['candidates']]
    longest = max(map(len, cands))
    idx = np.zeros((len(cands), longest), np.int64); valid = np.zeros_like(idx, bool)
    for i, c in enumerate(cands):
        idx[i, :len(c)], valid[i, :len(c)] = c, True
    v = torch.as_tensor(vectors[idx]).float(); mask = torch.as_tensor(valid)
    n = mask.sum(1).float()
    out = []
    for q in pool['questions']:
        cos = torch.einsum('qd,pgd->qpg', torch.as_tensor(vectors[q]).float(), v)
        x = (tau*cos).masked_fill(~mask[None], -1e9)
        out.append(((torch.logsumexp(x, 2)-torch.log(n)[None])/tau).mean(0).double())
    return torch.stack(out).numpy()


def ranks(sim, pool):
    r = []
    for i, a in enumerate(pool['answers']):
        order = np.lexsort((pool['ids'], -sim[i]))
        r.append(int(np.flatnonzero(order == a)[0])+1)
    return np.asarray(r)


def score_by_size(sim, pool):
    r = ranks(sim, pool)
    s = np.where(r <= 5, np.exp(-(r-1)), 0.)
    size = np.asarray([len(q) for q in pool['questions']])
    return float(s.mean()), {int(k): float(s[size == k].mean()) for k in np.unique(size)}


def variants(per, hd, extra_lme):
    """per: list of per-model score dicts; extra_lme: {tau: [per-model lme]}. Returns name -> similarity."""
    z = lambda key: sum(zscore(p[key]) for p in per)
    m = len(per)
    out = {
        'current: knn1+.5c+hd.25': z('knn1')+.5*z('centroid')+.25*m*hd,
        'knn1+.5c (no hd)': z('knn1')+.5*z('centroid'),
        'knn1+.5c+hd.1': z('knn1')+.5*z('centroid')+.1*m*hd,
        'knn1+.75c+hd.25': z('knn1')+.75*z('centroid')+.25*m*hd,
        'knn1+1c+hd.25': z('knn1')+1.*z('centroid')+.25*m*hd,
        'knn1+1.25c+hd.25': z('knn1')+1.25*z('centroid')+.25*m*hd,
        'knn1+1.5c+hd.25': z('knn1')+1.5*z('centroid')+.25*m*hd,
        'knn1+2c+hd.25': z('knn1')+2.*z('centroid')+.25*m*hd,
        'knn1+.25c+hd.25': z('knn1')+.25*z('centroid')+.25*m*hd,
        'knn2+.5c+hd.25': z('knn2')+.5*z('centroid')+.25*m*hd,
        'knn3+.5c+hd.25': z('knn3')+.5*z('centroid')+.25*m*hd,
        'centroid+hd.25': z('centroid')+.25*m*hd,
    }
    for tau, lst in extra_lme.items():
        zl = sum(zscore(x) for x in lst)
        out[f'lme{tau}+.5c+hd.25'] = zl+.5*z('centroid')+.25*m*hd
        out[f'lme{tau}+hd.25'] = zl+.25*m*hd
        out[f'lme{tau}+1c+hd.25'] = zl+1.*z('centroid')+.25*m*hd
    return out


def input_duplicates(tokens_np, plan_train_games, held):
    """Held-out games whose first 64 own actions exactly match some training game."""
    a = tokens_np[:, 0, :64].astype(np.int64)
    h = (a*np.arange(1, 65)[None]*1000003 % (2**61-1)).sum(1)  # cheap row hash
    key = lambda i: a[i].tobytes()
    train_hash = {}
    for i in range(plan_train_games):
        train_hash.setdefault(h[i], []).append(i)
    dup = 0
    for j in held:
        for i in train_hash.get(h[j], []):
            if key(i) == key(j):
                dup += 1; break
    return dup, len(held)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--se-checkpoints', nargs='+', required=True)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--out', default='experiments/stylometry/results/both2/review.json')
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read('experiments/stylometry/both2.json')
    tokens, train, pools, plan, _ = load(config, device)
    tok = tokens.cpu().numpy()
    index = np.load(SEM/'local_index.npy')
    n_train = sum(len(p['games']) for p in plan['train'])
    dup, total = input_duplicates(tok, n_train, index)
    print(f'held-out games whose first 64 own actions equal a training game: {dup}/{total}', flush=True)
    off_tok, player = official_tokens(out=config['output_dir'], decisions=config['max_decisions'])
    sets = {'aligned600': (merged_pool(pools), 'local')}
    for seed in range(args.seeds):
        for name, p in official_pools(player, seed).items():
            sets[name] = (p, 'official')
    vec = {'local': [], 'official': []}
    names = []
    for path in args.se_checkpoints:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
        m.load_state_dict(ck['model']); late = uses_late(ck)
        lv = np.zeros((len(tok), 128), np.float32)
        lv[index] = embed_se(m, tokens[torch.as_tensor(index, device=device)], load_se('local', device, late))
        vec['local'].append(lv)
        vec['official'].append(embed_se(m, torch.as_tensor(off_tok, device=device), load_se('official', device, late)))
        names.append(path.replace('\\', '/').split('/')[-2])
        del m; torch.cuda.empty_cache()
    report = {'input_duplicates': [dup, total], 'variants': {}, 'leave_one_out': {}}
    for set_name, (pool, kind) in sets.items():
        t = tok if kind == 'local' else off_tok
        per = [scores(v, t, pool) for v in vec[kind]]
        hd = per[0]['hd']
        lmes = {tau: [lme(v, pool, tau) for v in vec[kind]] for tau in (10, 20)}
        for vname, sim in variants(per, hd, lmes).items():
            report['variants'].setdefault(vname, {})[set_name] = score_by_size(sim, pool)
        z = lambda ps, key: sum(zscore(p[key]) for p in ps)
        full = z(per, 'knn1')+.5*z(per, 'centroid')+.25*len(per)*hd
        report['leave_one_out'].setdefault('all', {})[set_name] = score_by_size(full, pool)[0]
        for i, n in enumerate(names):
            ps = per[:i]+per[i+1:]
            sim = z(ps, 'knn1')+.5*z(ps, 'centroid')+.25*len(ps)*hd
            report['leave_one_out'].setdefault(f'without {n}', {})[set_name] = score_by_size(sim, pool)[0]
        print('done', set_name, flush=True)
    off = lambda d: float(np.mean([v[0] if isinstance(v, tuple) or isinstance(v, list) else v
                                   for k, v in d.items() if k.startswith('official')]))
    print('\n== aggregation variants (aligned600 overall | by query games 1/2/3/5 | official proxy mean)')
    for vname, d in report['variants'].items():
        tot, by = d['aligned600']
        print(f"{vname:26s} {tot:.4f} | " + ' '.join(f'{by[k]:.3f}' for k in sorted(by)) + f" | {off(d):.4f}")
    print('\n== leave one model out (aligned600 | official proxy mean)')
    for k, d in report['leave_one_out'].items():
        print(f"{k:22s} {d['aligned600']:.4f} | {off(d):.4f}")
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == '__main__':
    main()
