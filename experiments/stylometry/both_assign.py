"""Near one-to-one prior for the v2 questions.

The v2 README allows one player to answer several questions, but the top-1 collisions of a submitted file sit at
the level that wrong answers alone produce (--collisions prints the table), so the true answers are close to
distinct: 400 questions, at most a few sharing a candidate. This module turns a [questions, candidates]
similarity into soft-matching scores: every question takes one candidate, a candidate takes at most `cap`
questions (entropic matching, Sinkhorn). Row order then follows sim / temp + a per-candidate price, so a candidate
claimed strongly by one question is pushed down for the others. temp -> 0 gives the hard assignment.

python -m experiments.stylometry.both_assign --se-checkpoints a.pt b.pt [--official] [--collisions file.csv]
"""
import argparse
import itertools
from collections import Counter

import numpy as np
import torch

from .both_review import merged_pool, ranks
from .both_simulate import zscore


SIZE_SCALE = {}  # query games -> multiplier of the z-scored similarity (fit by size_scale on a local pool)


def size_scale(sim, pool):
    """Per query size, the multiplier a that makes softmax(a * z) fit the answers best."""
    z = torch.as_tensor(zscore(np.asarray(sim, np.float64)))
    size = np.asarray([len(q) for q in pool['questions']])
    answers = torch.as_tensor(np.asarray(pool['answers']))
    out = {}
    for k in sorted(set(size)):
        rows = torch.as_tensor(np.flatnonzero(size == k))
        grid = np.arange(.4, 6.01, .1)
        loss = [float(torch.nn.functional.cross_entropy(a*z[rows], answers[rows])) for a in grid]
        out[int(k)] = float(grid[int(np.argmin(loss))])
    return out


def sinkhorn(sim, temp=.3, cap=1., iters=300, scale=None):
    """Log-marginals [questions, candidates] of the soft matching; sim is z-scored per question first.
    scale: optional per-question multiplier (then temp 1 means calibrated logits)."""
    with np.errstate(invalid='ignore'):
        s = torch.as_tensor(zscore(np.asarray(sim, np.float64))/temp)
    s = torch.where(torch.isnan(s).all(1, keepdim=True), torch.zeros_like(s), s)   # a constant row has no preference
    if not torch.isfinite(s).all():
        raise ValueError('Non-finite similarity')
    if scale is not None:
        s = s*torch.as_tensor(np.asarray(scale, np.float64))[:, None]
    q, c = s.shape
    slack = cap*c-q
    if slack < 0:
        raise ValueError('More questions than candidate capacity')
    logk = torch.cat([s, torch.zeros(1, c, dtype=s.dtype)]) if slack > 0 else s
    row = torch.cat([torch.zeros(q, dtype=s.dtype), torch.log(torch.tensor([slack], dtype=s.dtype))]) if slack > 0 \
        else torch.zeros(q, dtype=s.dtype)
    col = torch.full((c,), float(np.log(cap)), dtype=s.dtype)
    v = torch.zeros(c, dtype=s.dtype)
    for _ in range(iters):
        u = row-torch.logsumexp(logk+v[None], 1)
        v = col-torch.logsumexp(logk+u[:, None], 0)
    out = (logk+u[:, None]+v[None])[:q].numpy()
    if not np.isfinite(out).all():
        raise ValueError('Non-finite matching scores')
    return out


def hungarian(sim):
    """Hard assignment on top, the remaining candidates in similarity order."""
    from scipy.optimize import linear_sum_assignment
    z = zscore(np.asarray(sim, np.float64))
    r, c = linear_sum_assignment(-z)
    out = z.copy()
    out[r, c] = z.max()+1
    return out


def gain(sim, pool):
    r = ranks(sim, pool)
    g = np.where(r <= 5, np.exp(-(r-1.)), 0.)
    size = np.asarray([len(q) for q in pool['questions']])
    return g.mean(), ' '.join(f'{g[size == n].mean():.3f}' for n in sorted(set(size))), (r == 1).mean()


def collision_table(top1, size):
    by = {k: Counter(np.asarray(top1)[size == k]) for k in sorted(set(size))}
    tab = {}
    for a, b in itertools.combinations_with_replacement(sorted(by), 2):
        tab[f'{a}-{b}'] = (sum(v*(v-1)//2 for v in by[a].values()) if a == b
                           else sum(by[a][c]*by[b][c] for c in by[a]))
    return tab


def report(name, sim, pool, verbose=True):
    size = np.asarray([len(q) for q in pool['questions']])
    top1 = sim.argmax(1)
    print(f'--- {name}: {len(pool["questions"])} questions, {sim.shape[1]} candidates, '
          f'distinct answers {len(set(np.asarray(pool["answers"]).tolist()))}, distinct top-1 {len(set(top1.tolist()))}')
    print('    top-1 collisions by query sizes:', collision_table(top1, size))
    rows = [('base', sim)]
    if sim.shape[0] <= sim.shape[1]:
        rows.append(('hard assignment', hungarian(sim)))
    for cap in (1., 1.5, 2.):
        if cap*sim.shape[1] < sim.shape[0]:
            continue
        for temp in (.1, .2, .3, .5, .8, 1.2):
            rows.append((f'soft cap{cap:g} temp{temp:g}', sinkhorn(sim, temp, cap)))
    out = {}
    for label, s in rows:
        total, by, top = gain(s, pool)
        out[label] = (total, top)
        if verbose:
            print(f'    {label:24s} {total:.4f} | {by} | top-1 {top:.3f}', flush=True)
    return out


def distinct(pool, seed, n=400):
    """Question rows with one question per answer player, query sizes kept balanced."""
    rng = np.random.default_rng(seed)
    answers = np.asarray(pool['answers'])
    size = np.asarray([len(q) for q in pool['questions']])
    count, pick = Counter(), []
    for a in rng.permutation(np.unique(answers))[:n]:
        rows = rng.permutation(np.flatnonzero(answers == a))
        best = min(rows, key=lambda r: count[size[r]])
        count[size[best]] += 1; pick.append(best)
    return np.asarray(pick)


def sub_pool(pool, rows):
    return {**pool, 'questions': [pool['questions'][i] for i in rows], 'answers': np.asarray(pool['answers'])[rows]}


def repeat_rows(pool, pairs, seed, n=400):
    """n question rows in which `pairs` players answer two questions and the others one."""
    rng = np.random.default_rng(seed)
    answers = np.asarray(pool['answers'])
    groups = [rng.permutation(np.flatnonzero(answers == a)) for a in rng.permutation(np.unique(answers))]
    double = [g for g in groups if len(g) >= 2][:pairs]
    used = {int(answers[g[0]]) for g in double}
    single = [g for g in groups if int(answers[g[0]]) not in used][:n-2*len(double)]
    return np.concatenate([g[:2] for g in double]+[g[:1] for g in single]).astype(np.int64)


def qq(vecs, questions):
    """Question-question similarity: mean over models of the cosine between mean game vectors."""
    out = 0.
    for v in vecs:
        c = np.stack([v[np.asarray(q)].astype(np.float64).mean(0) for q in questions])
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        out = out+c@c.T
    out = out/len(vecs)
    np.fill_diagonal(out, -1.)
    return out


def structure(sim, q2q, size, answers=None):
    """Statistics that depend on how often answers repeat; all computable on the real questions."""
    top1 = sim.argmax(1)
    tab = collision_table(top1, size)
    big = np.flatnonzero(size >= 3)
    sub = q2q[np.ix_(big, big)]
    iu = np.triu_indices(len(big), 1)
    pair_sims = sub[iu]
    order = np.argsort(-pair_sims)[:10]
    same_top = top1[big][iu[0]] == top1[big][iu[1]]
    best = sub.argmax(1)
    mutual = sum(1 for a in range(len(big)) if best[best[a]] == a and top1[big[a]] == top1[big[best[a]]])//2
    out = {'collisions': sum(tab.values()), 'collisions 3+ games': tab['3-3']+tab['3-5']+tab['5-5'],
           'collisions 1-5': tab['1-5'], 'collisions 1-1, 1-2, 2-2': tab['1-1']+tab['1-2']+tab['2-2'],
           'distinct top-1': len(set(top1.tolist())),
           'q-q sim of colliding 3+ pairs': float(np.median(pair_sims[same_top])) if same_top.any() else np.nan,
           'q-q sim 10th highest 3+ pair': float(pair_sims[order[-1]]),
           'q-q sim 99.9 pct 3+ pairs': float(np.percentile(pair_sims, 99.9)),
           'mutual best 3+ pairs with same top-1': int(mutual)}
    if answers is not None:
        truth = answers[big][iu[0]] == answers[big][iu[1]]
        out['true repeat pairs 3+'] = int(truth.sum())
        out['q-q sim of true 3+ pairs'] = float(np.median(pair_sims[truth])) if truth.any() else np.nan
    return out


def study(sim, vecs, pool, seeds, levels=(0, 25, 50, 100, 150)):
    size_all = np.asarray([len(q) for q in pool['questions']])
    q2q_all = qq(vecs, pool['questions'])
    grid = [('base', None), ('hard', 'hard')]+[(f'cap{c:g} temp{t:g}', (t, c)) for c in (1., 1.25, 1.5, 2.)
                                                for t in (.15, .2, .3, .4, .5, .7)]
    np.savez('experiments/stylometry/results/both2/local_sim.npz', similarity=sim, q2q=q2q_all, size=size_all,
             answers=np.asarray(pool['answers']))
    table, stats = {}, {}
    fit = size_scale(sim, pool)
    print('softmax multiplier per query size (fit on all local questions):', fit)
    per_row = np.asarray([fit[int(k)] for k in size_all])
    calibrated = [(f'calibrated cap{c:g} x{t:g}', (t, c)) for c in (1., 1.25, 1.5) for t in (.5, .7, 1., 1.4, 2.)]
    for pairs in levels:
        for seed in range(seeds):
            rows = repeat_rows(pool, pairs, seed)
            sub, s = sub_pool(pool, rows), sim[rows]
            for label, arg in grid:
                x = s if arg is None else hungarian(s) if arg == 'hard' else sinkhorn(s, *arg)
                table.setdefault(label, {}).setdefault(pairs, []).append(gain(x, sub)[0])
            for label, (t, c) in calibrated:
                x = sinkhorn(s, t, c, scale=per_row[rows])
                table.setdefault(label, {}).setdefault(pairs, []).append(gain(x, sub)[0])
            found = structure(s, q2q_all[np.ix_(rows, rows)], size_all[rows], np.asarray(sub['answers']))
            for k, v in found.items():
                stats.setdefault(k, {}).setdefault(pairs, []).append(v)
    print('--- local pool, 400 questions / 600 candidates; columns = players answering two questions: '
          + ' '.join(map(str, levels)))
    for label, row in table.items():
        print(f'    {label:20s} ' + ' '.join(f'{np.mean(row[m]):.4f}' for m in levels))
    print('--- structure statistics on the same pools')
    for label, row in stats.items():
        print(f'    {label:40s} ' + ' '.join(f'{np.nanmean(row[m]):8.3f}' for m in levels))


def summary(name, results):
    print(f'--- {name}: mean over {len(results)} draws (score, top-1)')
    for label in results[0]:
        print(f'    {label:24s} {np.mean([r[label][0] for r in results]):.4f}  {np.mean([r[label][1] for r in results]):.3f}')


def real(checkpoints, hd, device):
    """The same structure statistics on the real pub2 / priv2 questions."""
    from pathlib import Path
    import pandas as pd
    from .both_predict import predict_split
    from .both_setrain import SEEncoder, load_se, uses_late
    from .both_simulate import TESTS, official_tokens
    cand_tokens, cand_player = official_tokens(4, Path('experiments/stylometry/results/both2'), 128)
    models = []
    for path in checkpoints:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
        m.load_state_dict(ck['model']); m.eval(); m.late = uses_late(ck); models.append(m)
    n_pub = int(pd.read_csv(TESTS/'player_identification_test2_public.csv', usecols=['num_games'])['num_games'].sum())
    moves = {'pub2': {}, 'priv2': {}}
    for late in sorted({m.late for m in models}):
        cm, qm = load_se('official', device, late), load_se('questions', device, late)
        moves['pub2'][late], moves['priv2'][late] = (cm, qm[:n_pub]), (cm, qm[n_pub:])
    print('--- real questions (no answers): the same statistics')
    for prefix in ('pub2', 'priv2'):
        debug = {}
        predict_split(prefix, cand_tokens, cand_player, [], f'knn1+c2+hd{hd:g}', 4, device, 128, se_models=models,
                      se_moves=moves[prefix], debug=debug)
        q2q = qq(debug['vecs'], debug['pool']['questions'])
        for k, v in structure(debug['similarity'], q2q, debug['size']).items():
            print(f'    {prefix:6s} {k:40s} {v:8.3f}')
        np.savez(f'experiments/stylometry/results/both2/real_{prefix}_sim.npz', similarity=debug['similarity'],
                 q2q=q2q, size=debug['size'], ids=debug['pool']['ids'])


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--se-checkpoints', nargs='*', default=[])
    parser.add_argument('--official', action='store_true', help='also the official proxy pools')
    parser.add_argument('--seeds', type=int, default=4)
    parser.add_argument('--collisions', help='a submission csv: print its top-1 collision table')
    parser.add_argument('--hd', type=float, default=.5)
    parser.add_argument('--study', action='store_true', help='local pools with controlled repeats + the real questions')
    args = parser.parse_args()
    if args.collisions:
        import pandas as pd
        from .both_simulate import TESTS
        sub = pd.read_csv(args.collisions).set_index('question_id')
        for split in ('public', 'private'):
            q = pd.read_csv(TESTS/f'player_identification_test2_{split}.csv', usecols=['question_id', 'num_games'])
            print(split, collision_table(sub.loc[q.question_id, 'top_1'].to_numpy(), q.num_games.to_numpy()))
    if not args.se_checkpoints:
        return
    from .both_backend import base_score
    from .both_semove import OUT as SEM
    from .both_setrain import SEEncoder, embed_se, load_se, uses_late
    from .both_simulate import official_pools, official_tokens, scores
    from .both_train import load
    from .scale_data import read
    device = torch.device('cuda')
    config = read('experiments/stylometry/both2.json')
    tokens, _, pools, _, _ = load(config, device)
    tok = tokens.cpu().numpy()
    index = np.load(SEM/'local_index.npy')
    sets = {'aligned600': merged_pool(pools)}
    off_tok = None
    if args.official:
        off_tok, player = official_tokens(out='experiments/stylometry/results/both2', decisions=128)
        off_pools = {}
        for seed in range(args.seeds):
            off_pools.update(official_pools(player, seed))
    per, off_per, local_vecs = {k: [] for k in sets}, {}, []
    for path in args.se_checkpoints:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
        m.load_state_dict(ck['model']); spec = uses_late(ck)
        v = np.zeros((len(tok), 128), np.float32)
        v[index] = embed_se(m, tokens[torch.as_tensor(index, device=device)], load_se('local', device, spec))
        local_vecs.append(v)
        for k, pool in sets.items():
            per[k].append(scores(v, tok, pool))
        if args.official:
            ov = embed_se(m, torch.as_tensor(off_tok, device=device), load_se('official', device, spec))
            for k, pool in off_pools.items():
                off_per.setdefault(k, []).append(scores(ov, off_tok, pool))
        del m; torch.cuda.empty_cache()
    if args.study:
        study(base_score(per['aligned600']), local_vecs, sets['aligned600'], args.seeds)
        real(args.se_checkpoints, args.hd, device)
        return
    for k, pool in sets.items():
        sim = base_score(per[k])
        report(k, sim, pool)
        if k == 'aligned600':
            draws = [distinct(pool, seed) for seed in range(args.seeds)]
            summary('aligned600, one question per answer player (400 questions, 600 candidates)',
                    [report(f'{k} distinct draw {i}', sim[rows], sub_pool(pool, rows), verbose=i == 0)
                     for i, rows in enumerate(draws)])
    if args.official:
        total = {}
        for k, pool in off_pools.items():
            p = off_per[k]
            sim = (sum(zscore(x['knn1']) for x in p)+2*sum(zscore(x['centroid']) for x in p)+args.hd*len(p)*p[0]['hd'])
            total.setdefault('all', []).append(report(k, sim, pool, verbose=False))
        summary('official proxy', total['all'])


if __name__ == '__main__':
    main()
