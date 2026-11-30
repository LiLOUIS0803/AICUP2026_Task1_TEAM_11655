"""CPU-only preparation of a locked, player-disjoint retrieval evaluation."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

import numpy as np

from experiments.strength.go import parse_sgf, point, replay
from sgfmill import boards

RANKS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
VERSION = 1


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(path):
    s = Path(path).stat()
    return {'path': str(Path(path).resolve()), 'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def source(config):
    return sqlite3.connect(Path(config['source_db']).resolve().as_uri()+'?mode=ro', uri=True)


def validate_plan(plan):
    excluded = set(plan['excluded_players'])
    ids, hashes = set(), set()
    needed = plan['config']['reference_games']+max(plan['config']['query_games'])
    for player in plan['players']:
        pid = player['player_id']
        if pid in excluded or pid in ids:
            raise ValueError('Repeated or previously exposed player')
        ids.add(pid)
        if len(player['games']) != needed:
            raise ValueError('Incorrect reference/query allocation')
        for game in player['games']:
            if game['hash'] in hashes:
                raise ValueError('Repeated game within reference/query or across players')
            hashes.add(game['hash'])


def make_plan(config):
    out = Path(config['output_dir']); out.mkdir(parents=True, exist_ok=True)
    path = out/'plan.json'
    if path.exists():
        plan = read(path)
        if (plan['config'] != config or plan['version'] != VERSION
                or plan['source'] != fingerprint(config['source_db'])
                or plan['checkpoint_sha256'] != sha(config['checkpoint'])
                or plan['exclusion_sha256'] != {p: sha(p) for p in config['exclude_manifests']}):
            raise ValueError('Locked experiment provenance changed; use a new output directory')
        validate_plan(plan)
        return plan
    excluded = {p['player_id'] for f in config['exclude_manifests']
                for group in read(f)['splits'].values() for p in group}
    owners, conflicts, players = {}, set(), defaultdict(dict)
    with source(config) as db:
        rows = db.execute('SELECT rowid,uid,player_id,sequence_hash,color,parse_error,rank FROM games NOT INDEXED')
        for rowid, uid, pid, h, color, error, rank in rows:
            if error or not h:
                continue
            if h in owners and owners[h] != pid:
                conflicts.add(h)
            owners[h] = pid
            if color == 'B' and pid not in excluded:
                players[pid].setdefault(h, {'rowid': rowid, 'uid': uid, 'hash': h, 'rank': rank})
    by_rank = defaultdict(list)
    needed = config['reference_games']+max(config['query_games'])
    for pid, games in players.items():
        games = [g for h, g in games.items() if h not in conflicts]
        if len(games) >= needed:
            # Stratification only; rank is never an input to the encoder/retriever.
            rank = sorted(Counter(g['rank'] for g in games).items(), key=lambda x: (-x[1], x[0]))[0][0]
            by_rank[rank].append((pid, games))
    rng = random.Random(config['seed'])
    selected = []
    for rank in RANKS:
        if len(by_rank[rank]) < config['players_per_rank']:
            raise ValueError('Insufficient independent players in '+rank)
        chosen = rng.sample(sorted(by_rank[rank], key=lambda x: x[0]), config['players_per_rank'])
        for pid, games in chosen:
            selected.append({'player_id': pid, 'stratum': rank,
                             'games': rng.sample(sorted(games, key=lambda g: g['hash']), needed)})
    rng.shuffle(selected)
    # Lock 100 targets for each query size: 400 total questions, each player once.
    if len(selected) % len(config['query_games']):
        raise ValueError('Question groups must divide the player count')
    for i, player in enumerate(selected):
        player['primary_query_games'] = config['query_games'][i % len(config['query_games'])]
    plan = {'version': VERSION, 'config': config, 'source': fingerprint(config['source_db']),
            'checkpoint_sha256': sha(config['checkpoint']),
            'exclusion_sha256': {p: sha(p) for p in config['exclude_manifests']},
            'excluded_players': sorted(excluded), 'eligible_by_rank': {r: len(by_rank[r]) for r in RANKS},
            'cross_player_duplicate_hashes': len(conflicts), 'players': selected,
            'protocol': 'Frozen checkpoint; 100 disjoint references + 20 query games per fresh player. '
                        'Primary: one assigned query size per player. Secondary: all query sizes, '
                        'nested candidate subsets and 8-reference comparison. No tuning on outcomes.'}
    validate_plan(plan)
    save(path, plan)
    return plan


def compact_game(sgf, expected_hash, config):
    game = parse_sgf(sgf)
    if game.size != 19 or game.identity() != expected_hash:
        raise ValueError('Wrong board size or source SGF identity changed')
    # Validate the FULL game, not just the decision windows used below.
    replay(game, game.rules or config['fallback_rules'])
    board = boards.Board(19)
    if not board.apply_setup([point(p,19) for c,p in game.initial if c=='B'],
                             [point(p,19) for c,p in game.initial if c=='W'], []):
        raise ValueError('Invalid setup')
    selected = {own: stage for stage, start in enumerate(config['stage_starts'])
                for own in range(start, start+config['decisions_per_stage'])}
    n = len(selected)
    actions, phase = np.zeros(n, dtype=np.int64), np.zeros((n,6), dtype=np.float32)
    stages, mask = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    own, k = 0, 0
    for turn, (color, move) in enumerate(game.moves, 1):
        p = point(move, 19)
        if color == 'B':
            if own in selected:
                stage = selected[own]
                actions[k] = 361 if p is None else (18-p[0])*19+p[1]
                phase[k,:3] = [turn/400, own/200, len(board.list_occupied_points())/361]
                phase[k,3+stage] = 1
                stages[k], mask[k] = stage, True
                k += 1
            own += 1
        if p is not None:
            board.play(*p, color.lower())
        if own > max(selected):
            break
    if not mask.any():
        raise ValueError('No black decisions')
    return actions, phase, stages, mask


def prepare_player(task):
    config, player, signature, index = task
    path = Path(config['output_dir'])/'features'/f'{index:04d}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            if (str(a['signature']) != signature or list(a['hashes']) != [g['hash'] for g in player['games']]):
                raise ValueError('Feature cache provenance mismatch')
        return index
    arrays = []
    with source(config) as db:
        for record in player['games']:
            row = db.execute('SELECT uid,sgf FROM games WHERE rowid=?', (record['rowid'],)).fetchone()
            if row is None or row[0] != record['uid']:
                raise ValueError('Source row changed')
            arrays.append(compact_game(row[1], record['hash'], config))
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, actions=np.stack([a[0] for a in arrays]),
                            phase=np.stack([a[1] for a in arrays]), stages=np.stack([a[2] for a in arrays]),
                            mask=np.stack([a[3] for a in arrays]), signature=np.asarray(signature),
                            hashes=np.asarray([g['hash'] for g in player['games']]))
    tmp.replace(path)
    return index


def prepare(config):
    plan = make_plan(config)
    out = Path(config['output_dir']); (out/'features').mkdir(exist_ok=True)
    signature = sha(out/'plan.json')
    tasks = [(config,p,signature,i) for i,p in enumerate(plan['players'])]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config['workers']) as pool:
        for n, _ in enumerate(pool.map(prepare_player, tasks), 1):
            if n % 10 == 0 or n == len(tasks):
                progress = {'players': n, 'total_players': len(tasks), 'games': n*len(plan['players'][0]['games']),
                            'seconds': round(time.perf_counter()-started, 1)}
                save(out/'progress.json', progress)
                print(json.dumps(progress), flush=True)
    save(out/'features_complete.json', {'signature': signature, 'players': len(tasks),
                                      'games': sum(len(p['games']) for p in plan['players'])})
    return plan
