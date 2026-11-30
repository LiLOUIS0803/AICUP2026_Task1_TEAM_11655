"""The original 800 questions re-scored with the current SE models, which were trained with the 800 original
candidates as identities (set `more`). Per model: z(kNN3) + 0.5 z(centroid) on game embeddings and z(cosine of the
query games to the candidates' classifier rows); HD likelihood and one-to-one assignment as in big_predict.

The delivered file scores 1.0 on the public half, so its top-1 column is the answer key there: every variant is
scored on it, also with each question cut to its first 1/2/3/5 games (no assignment), to see how much margin it
has. The private half is compared with the delivered file. --output writes the chosen variant's 800 rows.
SE_MMAP=1 SEMOVE_DIR=<ft dir> SE_BLOCKS=<trunk> python -m experiments.stylometry.both_orig --checkpoints g*.pt
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn.functional as F

from .big_predict import centroid_similarity, handicap_likelihood, has_handicap, knn_similarity, zscore
from .both_more import extract, load_more
from .both_semove import OUT as SEM
from .both_setrain import SEEncoder, SEStore, embed_se, player_groups, uses_late
from .both_simulate import TESTS, tokenize
from .both_train import extra_players
from .scale_data import read

DELIVERED = 'experiments/stylometry/results/big1/submission_knn3_assign.csv'
VARIANTS = {'emb': (1., 0.), 'cls': (0., 1.), 'emb+cls': (1., 1.), 'emb+2cls': (1., 2.)}


def safe_tokens(pair):
    try:
        return tokenize(pair, 128)
    except ValueError:
        return None


def embed_rows(model, tokens, store, rows, device, batch=2048):
    out = []
    for lo in range(0, len(rows), batch):
        out.append(embed_se(model, torch.as_tensor(tokens[lo:lo+batch], device=device), store[rows[lo:lo+batch]]))
    return np.concatenate(out)


def exp_score(sim, answer, ids):
    total, hits = 0., 0
    for i, a in enumerate(answer):
        rank = int(np.flatnonzero(np.lexsort((ids, -sim[i])) == a)[0])+1
        total += math.exp(-(rank-1)) if rank <= 5 else 0.
        hits += rank == 1
    return total/len(answer), hits


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--variant', default='emb+cls', choices=list(VARIANTS))
    parser.add_argument('--output')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read('experiments/stylometry/both2.json')
    out_dir = Path(config['output_dir'])
    delivered = pd.read_csv(DELIVERED).set_index('question_id')

    # candidates: tokens in the order of the `more` rows of kind 1
    ctok, _ = extra_players(config, 'original')
    with np.load(out_dir/'extra_original.npz', allow_pickle=False) as a:
        cplayer = a['player']
    names = np.unique(cplayer)
    with np.load(out_dir/'more.npz', allow_pickle=False) as a:
        kind, mplayer = a['kind'], a['player']
    more_rows = np.flatnonzero(kind == 1)
    if len(more_rows) != len(ctok):
        raise ValueError('The `more` set does not hold the original candidate games')
    first_orig = int(mplayer[more_rows].min())
    frames = [pd.read_csv(TESTS/f'player_identification_candidates_{s}.csv', keep_default_na=False,
                          usecols=['sgf_content']) for s in ('public', 'private')]
    cflag = pd.concat(frames)['sgf_content'].map(has_handicap).to_numpy(dtype=float)

    # questions: public then private, row by row
    questions, pairs, owner = {}, [], []
    for split in ('public', 'private'):
        q = pd.read_csv(TESTS/f'player_identification_test_{split}.csv', keep_default_na=False)
        questions[split] = q
        for i, row in q.iterrows():
            for k in range(1, int(row['num_games'])+1):
                pairs.append((row[f'sgf_{k}'], 'B')); owner.append((split, i))
    with ProcessPoolExecutor(args.workers) as pool:
        toks = list(pool.map(safe_tokens, pairs, chunksize=100))
    ok = np.asarray([t is not None for t in toks])
    print(f'{len(pairs)} question games, {int((~ok).sum())} unreadable', flush=True)
    pairs = [p for p, o in zip(pairs, ok) if o]
    owner = [w for w, o in zip(owner, ok) if o]
    qtok = np.stack([t for t in toks if t is not None])
    qflag = np.asarray([float(has_handicap(s)) for s, _ in pairs])
    extract(config, 'origq', pairs, np.arange(len(pairs)))
    if len(np.load(SEM/'origq_index.npy')) != len(pairs):
        raise ValueError('Stored origq features belong to a different game list')

    groups_all = None
    per_model = []
    for path in args.checkpoints:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        arm = ck['arm']
        if not ck.get('more'):
            raise ValueError(f'{path} was not trained with the original candidates')
        m = SEEncoder(arm, ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
        m.load_state_dict(ck['model']); m.eval()
        late, mode, _ = uses_late(ck)
        if groups_all is None:
            groups_all = player_groups(np.load(SEM/'all_index.npy'), config)
            more_groups = load_more(config, 'more')[1]
        gpp = arm['games_per_player']
        n_all = sum(len(g) >= gpp for g in groups_all)
        kept = [g for g in more_groups if len(g) >= gpp]
        cls_of = {int(mplayer[g[0]]): n_all+i for i, g in enumerate(kept)}
        cand_class = np.asarray([cls_of[first_orig+i] for i in range(len(names))])
        w = F.normalize(m.base.classifier.data.float(), dim=-1).cpu().numpy()
        cv = embed_rows(m, ctok, SEStore(['more'], device, late, mode), more_rows, device)
        qv = embed_rows(m, qtok, SEStore(['origq'], device, late, mode), np.arange(len(qtok)), device)
        sample = np.random.default_rng(0).permutation(len(cv))[:4000]
        own = np.searchsorted(names, cplayer[sample])
        print(f"{path.replace(chr(92), '/').split('/')[-2]}: candidate games whose best training class is their own "
              f'candidate {np.mean((cv[sample]@w.T).argmax(1) == cand_class[own]):.3f}', flush=True)
        per_model.append((cv, qv, w[cand_class]))
        del m
        torch.cuda.empty_cache()

    rows_out = []
    for split, prefix in (('public', 'pub_'), ('private', 'priv_')):
        q = questions[split]
        ids = names[np.char.startswith(names, prefix)]
        id_pos = np.searchsorted(names, ids)
        cand_idx = np.stack([np.flatnonzero(cplayer == p) for p in ids])               # [400, 100]
        q_idx = [np.asarray([j for j, (s, i) in enumerate(owner) if s == split and i == qi]) for qi in q.index]
        if any(len(x) == 0 for x in q_idx):
            raise ValueError('A question has no readable game')
        old_top = np.searchsorted(ids, delivered.loc[q['question_id'], 'top_1'].to_numpy())

        parts = []   # per model (embedding part, classifier part) of the last call

        def similarity(cut, weights):
            e, c = 0., 0.
            parts.clear()
            for cv, qv, w in per_model:
                ref, query = cv[cand_idx], [qv[x[:cut]] for x in q_idx]
                em = zscore(knn_similarity(ref, query, 3, device))+.5*zscore(centroid_similarity(ref, query))
                cm = zscore(np.stack([(v@w[id_pos].T).mean(0) for v in query]))
                parts.append((em, cm))
                e, c = e+em, c+cm
            hd = handicap_likelihood(cflag[cand_idx], [qflag[x[:cut]] for x in q_idx])
            return weights[0]*e+weights[1]*c+.15*len(per_model)/4*hd

        print(f'\n{split}: {len(q)} questions, {len(ids)} candidates', flush=True)
        for name, weights in VARIANTS.items():
            line = []
            for cut in (1, 2, 3, 5, 10**6):
                sim = similarity(cut, weights)
                if split == 'public':
                    s, hits = exp_score(sim, old_top, ids)
                    line.append(f"{'all' if cut > 20 else cut} games {s:.4f} ({hits}/400)")
                else:
                    line.append(f"{'all' if cut > 20 else cut} games {int((sim.argmax(1) == old_top).sum())}/400")
            what = 'score against the known answers, no assignment' if split == 'public' else \
                'top-1 equal to the delivered file, no assignment'
            print(f'  {name:9s} {what}: ' + ' | '.join(line), flush=True)
        sim = similarity(10**6, VARIANTS[args.variant])
        assigned = linear_sum_assignment(-sim)[1]
        plain = sim.argmax(1)
        print(f'  {args.variant}, all games: assignment changes {int((assigned != plain).sum())} top-1 answers; '
              f'assigned top-1 differs from the delivered file in {int((assigned != old_top).sum())} questions; '
              f'median margin over the runner-up {np.median(np.sort(sim, 1)[:, -1]-np.sort(sim, 1)[:, -2]):.2f}')
        ranked = np.sort(sim, 1)
        margin = ranked[:, -1]-ranked[:, -2]
        if split == 'public':
            wrong = plain != old_top
            print('  plain answers by margin over the runner-up: ' + ' | '.join(
                f'below {t}: {int((margin < t).sum())} questions, {int((wrong & (margin < t)).sum())} wrong'
                for t in (5, 10, 15, 20)) + f' | margins of the wrong ones {np.round(margin[wrong], 1).tolist()}')
        for i in np.flatnonzero(assigned != old_top):
            order = np.lexsort((ids, -sim[i]))
            new, old = assigned[i], old_top[i]
            votes = ' '.join(f"{'E' if em[i, new] > em[i, old] else 'e'}{'C' if cm[i, new] > cm[i, old] else 'c'}"
                             for em, cm in parts)
            print(f"    {q.at[q.index[i], 'question_id']} ({len(q_idx[i])} games): delivered {ids[old]} "
                  f'(rank {int(np.flatnonzero(order == old)[0])+1} here, score {sim[i, old]:.1f}) -> '
                  f'{ids[new]} (score {sim[i, new]:.1f}, plain best {ids[plain[i]]}) | per model, capital = prefers '
                  f'the new answer (E embeddings, C classifier): {votes}')
        for i, qid in enumerate(q['question_id']):
            order = [assigned[i]]+[j for j in np.lexsort((ids, -sim[i])) if j != assigned[i]]
            rows_out.append([qid, *ids[order[:5]]])
    if args.output:
        pd.DataFrame(rows_out, columns=['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5']).to_csv(
            args.output, index=False)
        print(f'Wrote {args.output} ({len(rows_out)} rows)')


if __name__ == '__main__':
    main()
