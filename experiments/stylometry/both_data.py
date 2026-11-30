"""Both-color token cache for the v2 test set: a player's own decisions as black or white.

Held-out players (scale400 + big1 validation) never train; any game they appear in, from either
side, is removed from training. Their pools mimic v2: 10 candidate games per player and 400
questions of 1/2/3/5 games whose answers may repeat or never occur.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np

from .big_data import black_tokens
from .scale_data import RANKS, fingerprint, read, save, sha, source

VERSION = 1


def pool_protocol(players, rng, candidate_games, sizes):
    """Candidates get `candidate_games` games each; answers are drawn with replacement, query games disjoint."""
    pool = {'candidates': [], 'questions': []}
    remaining = {}
    for pid in sorted(players):
        games = rng.sample(players[pid], len(players[pid]))
        pool['candidates'].append({'player_id': pid, 'games': games[:candidate_games]})
        remaining[pid] = games[candidate_games:]
    order = sorted(remaining)
    for size in rng.sample(sizes, len(sizes)):
        pid = rng.choice([p for p in order if len(remaining[p]) >= size])
        pool['questions'].append({'answer': pid, 'num_games': size, 'games': remaining[pid][:size]})
        remaining[pid] = remaining[pid][size:]
    return pool


def make_plan(config):
    out = Path(config['output_dir']); out.mkdir(parents=True, exist_ok=True)
    path = out/'plan.json'
    keys = ('seed', 'source_db', 'held_out', 'exclude_manifests', 'candidate_games', 'question_sizes',
            'min_train_games', 'max_decisions')
    locked = {k: config[k] for k in keys}
    if path.exists():
        plan = read(path)
        if plan['config'] != locked or plan['version'] != VERSION or plan['source'] != fingerprint(config['source_db']):
            raise ValueError('Locked plan provenance changed; use a new output directory')
        return plan
    held = {name: [p['player_id'] for p in read(spec['plan'])[spec['key']]] for name, spec in config['held_out'].items()}
    held_ids = {pid for ids in held.values() for pid in ids}
    excluded = {p['player_id'] for f in config['exclude_manifests']
                for group in read(f)['splits'].values() for p in group}
    owners, conflicts, players, ranks = {}, set(), defaultdict(dict), {}
    with source(config) as db:
        for rowid, uid, pid, h, color, error, rank in db.execute(
                'SELECT rowid,uid,player_id,sequence_hash,color,parse_error,rank FROM games NOT INDEXED'):
            if error or not h:
                continue
            key = (h, color)
            # The same side of the same game under two IDs is a duplicate; two sides of one game are not.
            if key in owners and owners[key] != pid:
                conflicts.add(key)
            owners[key] = pid
            players[pid].setdefault(key, {'rowid': rowid, 'uid': uid, 'hash': h, 'color': color})
            ranks[pid] = rank
    clean = {pid: sorted((g for k, g in games.items() if k not in conflicts), key=lambda g: (g['hash'], g['color']))
             for pid, games in players.items() if pid not in excluded}
    held_hashes = {g['hash'] for pid in held_ids for g in clean.get(pid, [])}
    rng = random.Random(config['seed'])
    pools = {name: pool_protocol({pid: clean[pid] for pid in ids}, rng, config['candidate_games'],
                                 [s for s in config['question_sizes'] for _ in range(100)])
             for name, ids in held.items()}
    train = []
    for pid in sorted(clean):
        if pid in held_ids:
            continue
        games = [g for g in clean[pid] if g['hash'] not in held_hashes]
        if len(games) >= config['min_train_games']:
            train.append({'player_id': pid, 'rank': RANKS.index(ranks[pid]), 'games': games})
    plan = {'version': VERSION, 'config': locked, 'source': fingerprint(config['source_db']),
            'held_out_players': {k: len(v) for k, v in held.items()}, 'side_duplicates': len(conflicts),
            'removed_training_games_shared_with_held_out': sum(
                1 for pid in clean if pid not in held_ids for g in clean[pid] if g['hash'] in held_hashes),
            'train': train, 'pools': pools}
    save(path, plan)
    return plan


def all_records(plan):
    """Global order: train games, then per pool candidate games, then question games."""
    records = [g for p in plan['train'] for g in p['games']]
    for pool in plan['pools'].values():
        records += [g for p in pool['candidates'] for g in p['games']]
        records += [g for q in pool['questions'] for g in q['games']]
    return records


def side_tokens(sgf, expected_hash, color, config):
    """Rows 0-3 as black_tokens for `color`; row 4 holds [color (0 B, 1 W), HD>0, -1...]."""
    out = np.full((5, config['max_decisions']), -1, dtype=np.int16)
    out[:4] = black_tokens(sgf, expected_hash, config, color)
    out[4, 0] = int(color == 'W')
    out[4, 1] = int('HD[' in sgf[:30] and 'HD[0]' not in sgf[:30])
    return out


def extract_chunk(task):
    config, signature, index, records = task
    path = Path(config['output_dir'])/'chunks'/f'{index:04d}.npz'
    keys = [g['hash']+g['color'] for g in records]
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            if str(a['signature']) == signature and list(a['keys']) == keys:
                return index, int((~a['ok']).sum())
        raise ValueError('Chunk cache provenance mismatch')
    tokens = np.full((len(records), 5, config['max_decisions']), -1, dtype=np.int16)
    ok = np.zeros(len(records), dtype=bool)
    with source(config) as db:
        for i, record in enumerate(records):
            row = db.execute('SELECT uid,sgf FROM games WHERE rowid=?', (record['rowid'],)).fetchone()
            if row is None or row[0] != record['uid']:
                raise ValueError('Source row changed')
            try:
                tokens[i] = side_tokens(row[1], record['hash'], record['color'], config)
                ok[i] = True
            except ValueError:
                pass
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, tokens=tokens, ok=ok, signature=np.asarray(signature), keys=np.asarray(keys))
    tmp.replace(path)
    return index, int((~ok).sum())


def prepare(config):
    plan = make_plan(config)
    out = Path(config['output_dir']); (out/'chunks').mkdir(exist_ok=True)
    signature = sha(out/'plan.json')
    if (out/'tokens.npz').exists():
        with np.load(out/'tokens.npz', allow_pickle=False) as a:
            if str(a['signature']) == signature:
                return plan
    records = all_records(plan)
    size = config['chunk_games']
    tasks = [(config, signature, i, records[s:s+size]) for i, s in enumerate(range(0, len(records), size))]
    started, failed = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n, (_, bad) in enumerate(pool.map(extract_chunk, tasks), 1):
            failed += bad
            if n % 25 == 0 or n == len(tasks):
                print(json.dumps({'chunks': n, 'total': len(tasks), 'failed_games': failed,
                                  'seconds': round(time.perf_counter()-started, 1)}), flush=True)
    tokens, ok = [], []
    for i in range(len(tasks)):
        with np.load(out/'chunks'/f'{i:04d}.npz', allow_pickle=False) as a:
            tokens.append(a['tokens']); ok.append(a['ok'])
    tokens, ok = np.concatenate(tokens), np.concatenate(ok)
    train_games = sum(len(p['games']) for p in plan['train'])
    if not ok[train_games:].all():
        raise ValueError('Illegal or unreadable game in a held-out pool')
    np.savez(out/'tokens.npz', tokens=tokens, ok=ok, signature=np.asarray(signature))
    save(out/'features_complete.json', {'signature': signature, 'games': len(records), 'failed_train_games': int((~ok).sum()),
                                        'train_players': len(plan['train']), 'train_games': train_games,
                                        'held_out_players': plan['held_out_players'],
                                        'removed_training_games_shared_with_held_out':
                                            plan['removed_training_games_shared_with_held_out']})
    return plan
