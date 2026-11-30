"""v2 submission: original 800 rows copied from an earlier file, new pub2/priv2 rows from both-color models.

python -m experiments.stylometry.both_predict --checkpoints a.pt b.pt --original old.csv --output out.csv
New questions use kNN(1) + 0.5 centroid + HD likelihood, without one-to-one assignment: v2 answers repeat.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .both_simulate import TESTS, methods, model_vectors, official_tokens, scores, tokenize
from .both_transduct import csls
from .both_se import OUT as SE
from .both_sefuse import quality, summaries, trunk_sims
from .both_simulate import zscore
from .scale_data import read
from .scale_data import sha


def predict_split(prefix, cand_tokens, cand_player, checkpoints, method, workers, device, decisions=64, beta=0.,
                  se=None, se_weights=(0., 0., 0.), se_models=(), se_moves=None, assign=None, debug=None,
                  cls_models=(), cls_weight=0.):
    """assign: (temp, cap) of the soft one-to-one matching (both_assign.sinkhorn); debug: dict filled with the
    similarity before matching, the per-model game vectors, the pool and the tokens.
    cls_models: gallery-adapted models (both_galadapt --holdout none); each adds the cosine of the question games
    to the candidates' classifier rows, z-scored per question, times cls_weight."""
    split = 'public' if prefix == 'pub2' else 'private'
    questions = pd.read_csv(TESTS/f'player_identification_test2_{split}.csv', keep_default_na=False)
    keep = np.char.startswith(cand_player, prefix+'_')
    ctok, cplayer = cand_tokens[keep], cand_player[keep]
    ids = np.asarray(sorted(set(cplayer)))
    pairs, owner = [], []
    for i, row in questions.iterrows():
        for k in range(1, int(row['num_games'])+1):
            if not row[f'sgf_{k}'] or row[f'color_{k}'] not in ('B', 'W'):
                raise ValueError(f'Missing game or color in {row["question_id"]} #{k}')
            pairs.append((row[f'sgf_{k}'], row[f'color_{k}'])); owner.append(i)
    with ProcessPoolExecutor(workers) as pool:
        qtok = np.stack(list(pool.map(tokenize, pairs, [decisions]*len(pairs), chunksize=100)))
    tokens = np.concatenate([ctok, qtok])
    owner = np.asarray(owner)
    pool = {'ids': ids, 'candidates': [np.flatnonzero(cplayer == p) for p in ids],
            'questions': [len(ctok)+np.flatnonzero(owner == i) for i in range(len(questions))]}
    per = [scores(model_vectors(c, tokens, device), tokens, pool) for c in checkpoints]
    vecs = []
    if se_models:
        # se_moves: (candidate per-move SE [N, 64, 261], question per-move SE) aligned to ctok and qtok
        from .both_setrain import embed_se
        t = torch.as_tensor(tokens, device=device)
        for m in se_models:
            cm, qm = se_moves[m.late]
            if len(qm) != len(qtok):
                raise ValueError('Per-move SE question features do not match the question games')
            moves = torch.cat([cm[torch.as_tensor(np.flatnonzero(keep), device=cm.device)], qm])
            vecs.append(embed_se(m, t, moves))
            per.append(scores(vecs[-1], tokens, pool))
    custom = __import__('re').fullmatch(r'knn(\d)\+c([\d.]+)\+hd([\d.]+)', method)
    if custom:
        # e.g. knn1+c1.5+hd0.25: z-scored kNN + w * z-scored centroid, summed over models, + HD log-likelihood
        k, wc, wh = int(custom[1]), float(custom[2]), float(custom[3])
        similarity = (sum(zscore(p[f'knn{k}']) for p in per)+wc*sum(zscore(p['centroid']) for p in per)
                      + wh*len(per)*per[0]['hd'])
    else:
        similarity = methods(per, per[0]['hd'])[method]
    if cls_models:
        from .both_setrain import embed_se
        t = torch.as_tensor(tokens, device=device)
        total = 0.
        for m in cls_models:
            entry = m.candidates[prefix]
            if entry['ids'] != [str(i) for i in ids]:
                raise ValueError('Candidate order of the adapted checkpoint differs from this split')
            cm, qm = se_moves[m.late]
            moves = torch.cat([cm[torch.as_tensor(np.flatnonzero(keep), device=cm.device)], qm])
            v = embed_se(m, t, moves)
            rows = torch.as_tensor(entry['classes'], device=device)
            w = torch.nn.functional.normalize(m.base.classifier.data[rows].float(), dim=-1).cpu().numpy()
            total = total+zscore(np.stack([(v[q]@w.T).mean(0) for q in pool['questions']]))
        similarity = similarity+cls_weight*total
    if beta:
        similarity = csls(similarity, beta)
    if any(se_weights):
        # se: (candidate feats, candidate trunk, question feats, question trunk) aligned to ctok and qtok
        cf, ct, qf, qt = se
        feats, trunk = np.concatenate([cf[keep], qf]), np.concatenate([ct[keep], qt])
        if len(qf) != len(qtok):
            raise ValueError('SE question features do not match the question games')
        cent, knn = trunk_sims(trunk, pool)
        wq, wc, wk = se_weights
        similarity = zscore(similarity)+wq*zscore(quality(feats, pool))+wc*zscore(cent)+wk*zscore(knn)
    if debug is not None:
        debug.update(similarity=np.array(similarity), vecs=vecs, pool=pool, tokens=tokens,
                     size=questions['num_games'].to_numpy())
    if assign:
        from .both_assign import sinkhorn
        similarity = sinkhorn(similarity, *assign)
    rows = [[q, *ids[np.lexsort((ids, -similarity[i]))[:5]]] for i, q in enumerate(questions['question_id'])]
    stats = {'questions': len(rows), 'candidates': len(ids), 'query_games': len(pairs),
             'distinct_top1': len({r[1] for r in rows})}
    return rows, stats


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--checkpoints', nargs='*', default=[])
    parser.add_argument('--method', default='knn1+centroid+hd0.25')
    parser.add_argument('--original', default='experiments/stylometry/results/big1/submission_knn3_assign.csv')
    parser.add_argument('--output', default='experiments/stylometry/results/both1/submission_player_v2.csv')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--config', default='experiments/stylometry/both.json')
    parser.add_argument('--csls', type=float, default=0., help='hub penalty beta (0 = off)')
    parser.add_argument('--se-checkpoints', nargs='*', default=[], help='both_setrain checkpoints')
    parser.add_argument('--se', type=float, nargs=3, default=[0., 0., 0.], metavar=('QUALITY', 'TCENT', 'TKNN'),
                        help='weights of the SE-infinity signals (experiments.stylometry.both_se features)')
    parser.add_argument('--assign', type=float, nargs=2, metavar=('TEMP', 'CAP'),
                        help='soft one-to-one matching over the new questions (both_assign): temperature and '
                             'questions per candidate')
    parser.add_argument('--classifier-checkpoints', nargs='*', default=[],
                        help='both_galadapt --holdout none checkpoints: adds their candidate classifier')
    parser.add_argument('--classifier-weight', type=float, default=4.)
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read(args.config)
    decisions = config['max_decisions']
    cand_tokens, cand_player = official_tokens(args.workers, Path(config['output_dir']), decisions)
    rows, stats = [], {}
    se = {}
    if any(args.se):
        cf, ct = summaries(SE/'official.npz')
        qf, qt = summaries(SE/'questions.npz')
        if len(cf) != len(cand_tokens):
            raise ValueError('SE candidate features do not match the candidate games')
        n_pub = int(pd.read_csv(TESTS/'player_identification_test2_public.csv', usecols=['num_games'])['num_games'].sum())
        se = {'pub2': (cf, ct, qf[:n_pub], qt[:n_pub]), 'priv2': (cf, ct, qf[n_pub:], qt[n_pub:])}
    se_models, cls_models, se_moves = [], [], {}
    if args.se_checkpoints or args.classifier_checkpoints:
        from .both_setrain import SEEncoder, load_se, uses_late
        for path in [*args.se_checkpoints, *args.classifier_checkpoints]:
            ck = torch.load(path, map_location='cpu', weights_only=False)
            m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
            m.load_state_dict(ck['model']); m.eval(); m.late = uses_late(ck)
            if path in args.se_checkpoints:
                se_models.append(m)
            else:
                if ck.get('adapt', {}).get('holdout') != 'none':
                    raise ValueError(f'{path} was not trained on every candidate game')
                m.candidates = ck['candidates']; cls_models.append(m)
        n_pub = int(pd.read_csv(TESTS/'player_identification_test2_public.csv', usecols=['num_games'])['num_games'].sum())
        se_moves = {'pub2': {}, 'priv2': {}}
        for late in sorted({m.late for m in [*se_models, *cls_models]}):
            cm, qm = load_se('official', device, late), load_se('questions', device, late)
            if len(cm) != len(cand_tokens):
                raise ValueError('Per-move SE candidate features do not match the candidate games')
            se_moves['pub2'][late], se_moves['priv2'][late] = (cm, qm[:n_pub]), (cm, qm[n_pub:])
    for prefix in ('pub2', 'priv2'):
        r, stats[prefix] = predict_split(prefix, cand_tokens, cand_player, args.checkpoints, args.method,
                                         args.workers, device, decisions, args.csls, se.get(prefix), tuple(args.se),
                                         se_models, se_moves.get(prefix), args.assign, None, cls_models,
                                         args.classifier_weight)
        rows += r
        print(prefix, json.dumps(stats[prefix]), flush=True)
    sample = pd.read_csv(TESTS/'sample_submission_player_v2.csv')
    original = pd.read_csv(args.original)
    new = pd.DataFrame(rows, columns=sample.columns)
    merged = pd.concat([original, new]).set_index('question_id')
    if merged.index.duplicated().any() or set(merged.index) != set(sample['question_id']):
        raise ValueError('Question set differs from sample_submission_player_v2')
    submission = merged.loc[sample['question_id']].reset_index()
    pools = {}
    for name, prefix in (('candidates', ''), ('candidates2', '2')):
        for split, p in (('public', 'pub'), ('private', 'priv')):
            ids = pd.read_csv(TESTS/f'player_identification_{name}_{split}.csv', usecols=['player_id'])['player_id']
            pools[p+prefix] = set(ids)
    for row in submission.itertuples(index=False):
        top = list(row[1:])
        if len(set(top)) != 5 or not set(top) <= pools[row[0].split('_q_')[0]]:
            raise ValueError(f'Invalid Top-5 for {row[0]}')
    output = Path(args.output)
    submission.to_csv(output, index=False, encoding='utf-8', lineterminator='\n')
    stats.update({'method': args.method, 'csls': args.csls, 'se_weights': args.se, 'assign': args.assign,
                  'se_checkpoints': [{'path': c, 'sha256': sha(c)} for c in args.se_checkpoints],
                  'classifier_checkpoints': [{'path': c, 'sha256': sha(c)} for c in args.classifier_checkpoints],
                  'classifier_weight': args.classifier_weight if args.classifier_checkpoints else 0., 'config': args.config, 'original_rows_from': args.original, 'rows': len(submission),
                  'checkpoints': [{'path': c, 'sha256': sha(c)} for c in args.checkpoints]})
    output.with_suffix('.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print(f'Wrote {output} ({len(submission)} rows)')


if __name__ == '__main__':
    main()
