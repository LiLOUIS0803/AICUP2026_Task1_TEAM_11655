"""Compare models, ensembles and scoring methods for v2: local held-out pools and an official proxy.

The official proxy holds out 1/2/3/5 games of 400 distinct `candidates2` players (100 per size)
and keeps the rest of each player's 10 games as references, so reference counts vary (5-10).
python -m experiments.stylometry.both_simulate --checkpoints a.pt b.pt ...
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .big_train import TokenEncoder, embed
from .both_data import side_tokens
from .both_train import _decisions, load
from .scale_data import read

OUT = Path('experiments/stylometry/results/both1')
TESTS = Path('task1/tests_v2/tests')
CFG = {'max_decisions': 64, 'fallback_rules': 'chinese'}


def tokenize(pair, decisions=64):
    return side_tokens(pair[0], None, pair[1], {**CFG, 'max_decisions': decisions})


def _tok(task):
    return tokenize(task[:2], task[2])


def official_tokens(workers=8, out=OUT, decisions=64):
    path = Path(out)/'official2_tokens.npz'
    if not path.exists():
        frames = [pd.read_csv(TESTS/f'player_identification_candidates2_{s}.csv', keep_default_na=False)
                  for s in ('public', 'private')]
        df = pd.concat(frames)
        with ProcessPoolExecutor(workers) as pool:
            tasks = [(a, b, decisions) for a, b in zip(df['sgf_content'], df['color'])]
            tokens = np.stack(list(pool.map(_tok, tasks, chunksize=200)))
        np.savez(path, tokens=tokens, player=df['player_id'].to_numpy().astype(str))
    with np.load(path, allow_pickle=False) as a:
        return a['tokens'], a['player']


def official_pools(player, seed=0):
    rng = np.random.default_rng(seed)
    pools = {}
    for prefix in ('pub2', 'priv2'):
        ids = np.asarray(sorted({p for p in player if p.startswith(prefix+'_')}))
        games = [np.flatnonzero(player == p) for p in ids]
        answers = rng.permutation(len(ids))[:400]
        sizes = rng.permutation(np.repeat([1, 2, 3, 5], 100))
        candidates, questions = [list(g) for g in games], []
        for a, n in zip(answers, sizes):
            held = rng.permutation(candidates[a])[:n]
            questions.append(np.asarray(held))
            candidates[a] = [g for g in candidates[a] if g not in set(held)]
        pools[f'official_{prefix}_seed{seed}'] = {'ids': ids, 'candidates': candidates, 'questions': questions,
                                                  'answers': answers}
    return pools


def scores(vectors, tokens, pool, ks=(1, 2, 3)):
    """Ragged-safe centroid, kNN and same-color kNN similarities plus the HD log-likelihood."""
    longest = max(len(c) for c in pool['candidates'])
    index = np.zeros((len(pool['candidates']), longest), dtype=np.int64)
    valid = np.zeros_like(index, dtype=bool)
    for i, c in enumerate(pool['candidates']):
        index[i, :len(c)], valid[i, :len(c)] = c, True
    v, valid_t = torch.as_tensor(vectors[index]), torch.as_tensor(valid)
    color = torch.as_tensor(tokens[index, 4, 0].astype(np.int64))
    hd = tokens[index, 4, 1].astype(float)*valid
    rate = (hd.sum(1)+1)/(valid.sum(1)+6)
    centers = F.normalize((v.double()*valid_t[..., None]).sum(1), dim=-1)
    out = {'centroid': [], 'hd': [], **{f'knn{k}': [] for k in ks}, **{f'same{k}': [] for k in ks}}
    for q in pool['questions']:
        qv = torch.as_tensor(vectors[q])
        out['centroid'].append(F.normalize(qv.double().mean(0), dim=-1)@centers.T)
        flags = tokens[q, 4, 1].astype(float)
        out['hd'].append(torch.as_tensor(flags.sum()*np.log(rate)+(len(q)-flags.sum())*np.log(1-rate)))
        cos = torch.einsum('qd,pgd->qpg', qv, v).masked_fill(~valid_t[None], -2.)
        same = (color[None] == torch.as_tensor(tokens[q, 4, 0].astype(np.int64))[:, None, None]) & valid_t[None]
        for k in ks:
            out[f'knn{k}'].append(cos.topk(k, dim=2).values.mean(2).mean(0).double())
            pick = torch.where(same.sum(2, keepdim=True) >= k, cos.masked_fill(~same, -2.), cos)
            out[f'same{k}'].append(pick.topk(k, dim=2).values.mean(2).mean(0).double())
    return {name: torch.stack(rows).numpy() for name, rows in out.items()}


def zscore(x):
    return (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True)


def exp_score(similarity, pool):
    total = []
    for i, answer in enumerate(pool['answers']):
        order = np.lexsort((pool['ids'], -similarity[i]))
        rank = int(np.flatnonzero(order == answer)[0])+1
        total.append(math.exp(-(rank-1)) if rank <= 5 else 0.)
    return float(np.mean(total))


def methods(per_model, hd):
    """Each method sums z-scored similarities over the models given."""
    z = lambda name: sum(zscore(s[name]) for s in per_model)
    out = {}
    for k in (1, 2, 3):
        out[f'knn{k}+centroid'] = z(f'knn{k}')+.5*z('centroid')
        out[f'same{k}+centroid'] = z(f'same{k}')+.5*z('centroid')
    for w in (.1, .25, .5):
        out[f'same2+centroid+hd{w}'] = out['same2+centroid']+w*len(per_model)*hd
        out[f'knn2+centroid+hd{w}'] = out['knn2+centroid']+w*len(per_model)*hd
        out[f'knn1+centroid+hd{w}'] = out['knn1+centroid']+w*len(per_model)*hd
    return out


def _width(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    return state['model']['position.weight'].shape[0]


def model_vectors(path, tokens, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = TokenEncoder(state['arm'], state['players'], _decisions(state)).to(device)
    model.load_state_dict(state['model'])
    return embed(model, torch.as_tensor(tokens, device=device), np.arange(len(tokens)))[0]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--config', default='experiments/stylometry/both.json')
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read(args.config)
    local_tokens, _, local_pools, _, _ = load(config, device)
    local_np = local_tokens.cpu().numpy()
    used = np.unique(np.concatenate([np.concatenate([np.ravel(c) for c in p['candidates']]+list(p['questions']))
                                     for p in local_pools.values()]))
    out = Path(config['output_dir'])
    off_tokens, player = official_tokens(out=out, decisions=config['max_decisions'])
    pools = {**{f'local_{k}': v for k, v in local_pools.items()}}
    for seed in range(args.seeds):
        pools.update(official_pools(player, seed))
    names = [Path(c).parent.name for c in args.checkpoints]
    sims = {}
    for name, path in zip(names, args.checkpoints):
        lv = np.zeros((len(local_np), 128), dtype=np.float32)
        lv[used] = model_vectors(path, local_np[used][..., :_width(path)], device)
        ov = model_vectors(path, off_tokens[..., :_width(path)], device)
        for pool_name, pool in pools.items():
            v, t = (lv, local_np) if pool_name.startswith('local') else (ov, off_tokens)
            sims[name, pool_name] = scores(v, t, pool)
    combos = [[n] for n in names]+([names] if len(names) > 1 else [])
    combos += [[a, b] for i, a in enumerate(names) for b in names[i+1:]] if len(names) > 2 else []
    table = {}
    for combo in combos:
        key = '+'.join(combo)
        for pool_name, pool in pools.items():
            per = [sims[n, pool_name] for n in combo]
            for method, s in methods(per, per[0]['hd']).items():
                table.setdefault(key, {}).setdefault(method, {})[pool_name] = exp_score(s, pool)
    summary = {}
    for key, by_method in table.items():
        for method, by_pool in by_method.items():
            off = [v for p, v in by_pool.items() if p.startswith('official')]
            summary.setdefault(key, {})[method] = {'local_validation': by_pool['local_validation'],
                                                   'local_final': by_pool['local_final'],
                                                   'official_proxy_mean': float(np.mean(off))}
    (out/'simulation.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    for key, by_method in summary.items():
        for method, r in by_method.items():
            print(f"{key} | {method} | val {r['local_validation']:.4f} | final {r['local_final']:.4f} | "
                  f"official {r['official_proxy_mean']:.4f}")


if __name__ == '__main__':
    main()
