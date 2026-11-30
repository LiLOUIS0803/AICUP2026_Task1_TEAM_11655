"""Large-scale black-decision token cache: all eligible training players plus held-out pools."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time

import numpy as np

from experiments.strength.go import parse_sgf, point, replay
from sgfmill import boards

from .scale_data import RANKS, fingerprint, read, save, sha, source

VERSION = 1


def black_tokens(sgf, expected_hash, config, target='B'):
    """First `max_decisions` decisions of `target`: action, 1-based turn, prior occupancy, prior opponent action."""
    game = parse_sgf(sgf)
    # expected_hash None: official test SGFs, which have no training-index identity to check.
    if game.size != 19 or (expected_hash is not None and game.identity() != expected_hash):
        raise ValueError('Wrong board size or source SGF identity changed')
    replay(game, game.rules or config['fallback_rules'])
    board = boards.Board(19)
    if not board.apply_setup([point(p,19) for c,p in game.initial if c=='B'],
                             [point(p,19) for c,p in game.initial if c=='W'], []):
        raise ValueError('Invalid setup')
    k = config['max_decisions']
    out = np.full((4, k), -1, dtype=np.int16)
    own, previous = 0, -1
    for turn, (color, move) in enumerate(game.moves, 1):
        p = point(move, 19)
        action = 361 if p is None else (18-p[0])*19+p[1]
        if color == target:
            out[:, own] = action, turn, len(board.list_occupied_points()), previous
            own += 1
            if own == k:
                break
        else:
            previous = action
        if p is not None:
            board.play(*p, color.lower())
    if own == 0:
        raise ValueError('No decisions for the target color')
    return out


def held_out(config):
    final = read(config['final_plan'])
    excluded = {p['player_id'] for f in config['exclude_manifests']
                for group in read(f)['splits'].values() for p in group}
    return final, excluded


def make_plan(config):
    out = Path(config['output_dir']); out.mkdir(parents=True, exist_ok=True)
    path = out/'plan.json'
    keys = ('seed', 'source_db', 'final_plan', 'exclude_manifests', 'validation_per_rank',
            'reference_games', 'query_games', 'min_train_games', 'max_decisions')
    locked = {k: config[k] for k in keys}
    if path.exists():
        plan = read(path)
        if plan['config'] != locked or plan['version'] != VERSION or plan['source'] != fingerprint(config['source_db']):
            raise ValueError('Locked plan provenance changed; use a new output directory')
        return plan
    final, excluded = held_out(config)
    final_ids = {p['player_id'] for p in final['players']}
    owners, conflicts, players, ranks = {}, set(), defaultdict(dict), {}
    with source(config) as db:
        for rowid, uid, pid, h, color, error, rank in db.execute(
                'SELECT rowid,uid,player_id,sequence_hash,color,parse_error,rank FROM games NOT INDEXED'):
            if error or not h or color != 'B':
                continue
            # Only identical BLACK sequences under two IDs are duplicates for black-player identification.
            if h in owners and owners[h] != pid:
                conflicts.add(h)
            owners[h] = pid
            players[pid].setdefault(h, {'rowid': rowid, 'uid': uid, 'hash': h})
            ranks[pid] = rank
    pools = {pid: sorted((g for h, g in games.items() if h not in conflicts), key=lambda g: g['hash'])
             for pid, games in players.items() if pid not in excluded and pid not in final_ids}
    needed = config['reference_games']+max(config['query_games'])
    rng = random.Random(config['seed'])
    validation = []
    for rank in RANKS:
        eligible = sorted(pid for pid, games in pools.items() if ranks[pid] == rank and len(games) >= needed)
        for pid in rng.sample(eligible, config['validation_per_rank']):
            validation.append({'player_id': pid, 'stratum': rank, 'games': rng.sample(pools[pid], needed)})
    rng.shuffle(validation)
    for i, player in enumerate(validation):
        player['primary_query_games'] = config['query_games'][i % len(config['query_games'])]
    taken = {p['player_id'] for p in validation}
    train = [{'player_id': pid, 'rank': RANKS.index(ranks[pid]), 'games': games}
             for pid, games in sorted(pools.items()) if pid not in taken and len(games) >= config['min_train_games']]
    hashes = [g['hash'] for p in train+validation for g in p['games']]
    hashes += [g['hash'] for p in final['players'] for g in p['games']]
    if len(hashes) != len(set(hashes)):
        raise ValueError('A game is shared between players or splits')
    plan = {'version': VERSION, 'config': locked, 'source': fingerprint(config['source_db']),
            'final_plan_sha256': sha(config['final_plan']), 'excluded_players': sorted(excluded),
            'black_duplicate_hashes': len(conflicts), 'train': train, 'validation': validation,
            'protocol': 'Training players exclude validation, the scale400 final pool and earlier pilot players. '
                        'Validation selects models; scale400 is reported once per chosen model for comparison.'}
    save(path, plan)
    return plan


def all_records(plan, final):
    """Global game order: train, validation, final. Ranks attach to players, never to model inputs."""
    records = []
    for split, players in (('train', plan['train']), ('validation', plan['validation']), ('final', final['players'])):
        for j, player in enumerate(players):
            records += [(split, j, g) for g in player['games']]
    return records


def extract_chunk(task):
    config, signature, index, records = task
    path = Path(config['output_dir'])/'chunks'/f'{index:04d}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            if str(a['signature']) == signature and list(a['hashes']) == [g['hash'] for g in records]:
                return index, int((~a['ok']).sum())
        raise ValueError('Chunk cache provenance mismatch')
    tokens = np.full((len(records), 4, config['max_decisions']), -1, dtype=np.int16)
    ok = np.zeros(len(records), dtype=bool)
    with source(config) as db:
        for i, record in enumerate(records):
            row = db.execute('SELECT uid,sgf FROM games WHERE rowid=?', (record['rowid'],)).fetchone()
            if row is None or row[0] != record['uid']:
                raise ValueError('Source row changed')
            try:
                tokens[i] = black_tokens(row[1], record['hash'], config)
                ok[i] = True
            except ValueError:
                pass
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, tokens=tokens, ok=ok, signature=np.asarray(signature),
                 hashes=np.asarray([g['hash'] for g in records]))
    tmp.replace(path)
    return index, int((~ok).sum())


def prepare(config):
    plan = make_plan(config)
    final, _ = held_out(config)
    if sha(config['final_plan']) != plan['final_plan_sha256']:
        raise ValueError('Final plan changed')
    out = Path(config['output_dir']); (out/'chunks').mkdir(exist_ok=True)
    signature = sha(out/'plan.json')
    if (out/'tokens.npz').exists():
        with np.load(out/'tokens.npz', allow_pickle=False) as a:
            if str(a['signature']) == signature:
                return plan
    records = all_records(plan, final)
    size = config['chunk_games']
    tasks = [(config, signature, i, [r[2] for r in records[s:s+size]])
             for i, s in enumerate(range(0, len(records), size))]
    started, failed = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n, (_, bad) in enumerate(pool.map(extract_chunk, tasks), 1):
            failed += bad
            if n % 20 == 0 or n == len(tasks):
                print(json.dumps({'chunks': n, 'total': len(tasks), 'failed_games': failed,
                                  'seconds': round(time.perf_counter()-started, 1)}), flush=True)
    tokens, ok = [], []
    for i in range(len(tasks)):
        with np.load(out/'chunks'/f'{i:04d}.npz', allow_pickle=False) as a:
            tokens.append(a['tokens']); ok.append(a['ok'])
    tokens, ok = np.concatenate(tokens), np.concatenate(ok)
    split = np.asarray([('train', 'validation', 'final').index(r[0]) for r in records], dtype=np.int8)
    player = np.asarray([r[1] for r in records], dtype=np.int32)
    held = split > 0
    if not ok[held].all():
        # Held-out pools need every reserved game; skipping one would change the protocol.
        raise ValueError('Illegal or unreadable game in a held-out pool')
    np.savez(out/'tokens.npz', tokens=tokens, ok=ok, split=split, player=player, signature=np.asarray(signature))
    save(out/'features_complete.json', {'signature': signature, 'games': len(records),
                                        'failed_train_games': int((~ok).sum()),
                                        'train_players': len(plan['train']),
                                        'validation_players': len(plan['validation']),
                                        'final_players': len(final['players'])})
    return plan
