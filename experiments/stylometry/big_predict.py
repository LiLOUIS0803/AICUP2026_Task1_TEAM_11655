"""python -m experiments.stylometry.big_predict --checkpoint ... --tests task1/tests --output ...

Official Top-5 submission: public then private, rows in sample_submission order.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
import torch

from .big_data import black_tokens
from .big_train import TokenEncoder, embed, normalize
from .scale_data import sha

CONFIG = {'max_decisions': 128, 'fallback_rules': 'chinese'}


def tokenize(sgf):
    try:
        return black_tokens(sgf, None, CONFIG)
    except ValueError:
        return None


def tokenize_all(sgfs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tokens = list(pool.map(tokenize, sgfs, chunksize=200))
    ok = np.asarray([t is not None for t in tokens])
    return np.stack([t for t in tokens if t is not None]), ok


def encode(model, tokens, ok, device):
    vectors, _ = embed(model, torch.as_tensor(tokens, device=device), np.arange(len(tokens)))
    out = np.full((len(ok), vectors.shape[1]), np.nan, dtype=np.float32)
    out[ok] = vectors
    return out


def cache_official(tests, workers, path):
    """Candidate-game tokens of both official pools, for training with their player labels."""
    tokens, owners, offset = [], [], 0
    for split in ('public', 'private'):
        candidates = pd.read_csv(tests/f'player_identification_candidates_{split}.csv', keep_default_na=False)
        ids = {p: j+offset for j, p in enumerate(sorted(candidates['player_id'].unique()))}
        t, ok = tokenize_all(candidates['sgf_content'].tolist(), workers)
        tokens.append(t)
        owners.append(candidates['player_id'].map(ids).to_numpy()[ok])
        offset += len(ids)
    np.savez(path, tokens=np.concatenate(tokens), owner=np.concatenate(owners))


def pool_vectors(model, ctok, cok, owner, ids, qtok, qok, question_index, questions, device):
    """Per-player candidate vectors [P, R, d] and one [games, d] array per question."""
    cv, qv = encode(model, ctok, cok, device), encode(model, qtok, qok, device)
    reference = np.stack([cv[(owner == p) & cok] for p in ids])
    query = []
    for i, row in questions.iterrows():
        keep = (question_index == i) & qok
        if not keep.any():
            raise ValueError(f'No readable query game in {row["question_id"]}')
        query.append(qv[keep])
    return reference, query


def centroid_similarity(reference, query):
    centers = normalize(reference.astype(np.float64).mean(1))
    return np.stack([normalize(q.astype(np.float64).mean(0)) for q in query])@centers.T


def knn_similarity(reference, query, k, device):
    """Mean, over query games, of the mean cosine to each player's k nearest reference games."""
    players, games, width = reference.shape
    flat = torch.as_tensor(reference, device=device).reshape(-1, width)
    rows = []
    for q in query:
        cosine = torch.as_tensor(q, device=device)@flat.T
        rows.append(cosine.reshape(len(q), players, games).topk(k, dim=2).values.mean(2).mean(0))
    return torch.stack(rows).double().cpu().numpy()


def has_handicap(sgf):
    found = re.search(r'HD\[(\d+)\]', sgf)
    return found is not None and int(found[1]) > 0


def handicap_likelihood(reference_flags, query_flags, a=1., b=5.):
    """Binomial log-likelihood of each question's HD>0 count under each player's smoothed rate."""
    rate = (reference_flags.sum(1)+a)/(reference_flags.shape[1]+a+b)
    return np.stack([q.sum()*np.log(rate)+(len(q)-q.sum())*np.log(1-rate) for q in query_flags])


def zscore(x):
    return (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True)


def predict_split(models, tests, split, workers, device, assign=False, knn=0, centroid_weight=.5, hd_weight=.15):
    candidates = pd.read_csv(tests/f'player_identification_candidates_{split}.csv', keep_default_na=False)
    questions = pd.read_csv(tests/f'player_identification_test_{split}.csv', keep_default_na=False)
    if set(candidates['color']) != {'B'}:
        raise ValueError('Candidates must be black games')
    ctok, cok = tokenize_all(candidates['sgf_content'].tolist(), workers)
    ids = np.asarray(sorted(candidates['player_id'].unique()))
    owner = candidates['player_id'].to_numpy()
    games = [(i, k) for i, row in questions.iterrows() for k in range(1, int(row['num_games'])+1)]
    for i, k in games:
        if not questions.at[i, f'sgf_{k}'] or questions.at[i, f'color_{k}'] != 'B':
            raise ValueError(f'Missing or non-black query game {questions.at[i, "question_id"]} #{k}')
    qtok, qok = tokenize_all([questions.at[i, f'sgf_{k}'] for i, k in games], workers)
    question_index = np.asarray([i for i, _ in games])
    vectors = [pool_vectors(m, ctok, cok, owner, ids, qtok, qok, question_index, questions, device) for m in models]
    sims = [centroid_similarity(*v) for v in vectors]
    if knn:
        sim = sum(zscore(knn_similarity(*v, knn, device)) for v in vectors)+centroid_weight*sum(zscore(x) for x in sims)
        flags = candidates['sgf_content'].map(has_handicap).to_numpy(dtype=float)
        query_flags = [np.asarray([has_handicap(questions.at[j, f'sgf_{k}']) for j, k in games if j == i], dtype=float)
                       for i in questions.index]
        sim = sim+hd_weight*handicap_likelihood(np.stack([flags[owner == p] for p in ids]), query_flags)
    else:
        # Ensembles sum per-question z-scored similarities; one model keeps raw cosine.
        sim = sims[0] if len(sims) == 1 else sum(zscore(x) for x in sims)
    # Optional ASSUMPTION: each candidate answers exactly one question; the assigned player goes
    # first and the remaining four keep cosine order.
    assigned = linear_sum_assignment(-sim)[1] if assign else None
    rows, top1, changed = [], [], 0
    for i, row in questions.iterrows():
        order = list(np.lexsort((ids, -sim[i])))
        if assign:
            changed += int(order[0] != assigned[i])
            order = [assigned[i]]+[j for j in order if j != assigned[i]]
        rows.append([row['question_id'], *ids[order[:5]]])
        top1.append(sim[i, order[0]]-sim[i, order[1]])
    stats = {'candidate_games': len(candidates), 'unreadable_candidate_games': int((~cok).sum()),
             'query_games': len(games), 'unreadable_query_games': int((~qok).sum()),
             'distinct_top1_players': len({r[1] for r in rows}), 'median_top1_margin': float(np.median(top1)),
             'one_to_one_assignment': assign, 'top1_changed_by_assignment': changed, 'knn': knn}
    return rows, stats


def check(submission, sample, tests):
    if list(submission['question_id']) != list(sample['question_id']) or list(submission.columns) != list(sample.columns):
        raise ValueError('Submission rows/columns differ from sample_submission')
    pools = {s: set(pd.read_csv(tests/f'player_identification_candidates_{s}.csv', usecols=['player_id'])['player_id'])
             for s in ('public', 'private')}
    for row in submission.itertuples(index=False):
        top = list(row[1:])
        pool = pools['public' if row[0].startswith('pub_') else 'private']
        if len(set(top)) != 5 or not set(top) <= pool:
            raise ValueError(f'Invalid Top-5 for {row[0]}')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs='+', default=['experiments/stylometry/results/big1/arms/prefix32/best.pt'])
    parser.add_argument('--tests', default='task1/tests')
    parser.add_argument('--output', default='experiments/stylometry/results/big1/submission_player.csv')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--assign', action='store_true', help='assume each candidate answers exactly one question')
    parser.add_argument('--knn', type=int, default=0, help='k nearest reference games; 0 keeps centroid-only scoring')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-official', help='only write official candidate tokens to this .npz')
    args = parser.parse_args()
    tests, device = Path(args.tests), torch.device(args.device)
    if args.cache_official:
        cache_official(tests, args.workers, args.cache_official)
        return
    models, states = [], []
    for path in args.checkpoints:
        state = torch.load(path, map_location='cpu', weights_only=False)
        model = TokenEncoder(state['arm'], state['players'], CONFIG['max_decisions']).to(device)
        model.load_state_dict(state['model'])
        models.append(model); states.append(state)
    rows, stats = [], {}
    for split in ('public', 'private'):
        r, stats[split] = predict_split(models, tests, split, args.workers, device, args.assign, args.knn)
        rows += r
        print(split, json.dumps(stats[split]), flush=True)
    sample = pd.read_csv(tests/'sample_submission_player.csv')
    submission = pd.DataFrame(rows, columns=sample.columns).set_index('question_id').loc[sample['question_id']].reset_index()
    check(submission, sample, tests)
    output = Path(args.output)
    submission.to_csv(output, index=False, encoding='utf-8', lineterminator='\n')
    stats.update({'checkpoints': [{'path': p, 'sha256': sha(p), 'step': st['step'], 'arm': st['name']}
                                  for p, st in zip(args.checkpoints, states)], 'rows': len(submission)})
    (output.with_suffix('.json')).write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(f'Wrote {output} ({len(submission)} rows)')


if __name__ == '__main__':
    main()
