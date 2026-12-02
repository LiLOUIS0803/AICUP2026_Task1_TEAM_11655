"""Held-out players for the local evaluation pools, chosen from data.sqlite (CPU).

Writes the two player lists that both_data reads through both2.json "held_out":
  results/scale400/plan.json {"players": [...]}     400 "final" players, 40 per rank stratum (seed 20261102)
  results/big1/plan.json     {"validation": [...]}  200 validation players, 20 per rank stratum (seed 20261103)
Eligibility as in the competition runs (scale_data / big_data): at least 120 distinct black games whose move
sequence no other player ID shares; the rank stratum is the player's most frequent rank.
During the competition 48 players of two early pilots were also excluded and the lists came from those modules;
this script reproduces the selection rule, not the exact same players. The final models train with --more
--more-val, so every player is trained on and only the local-pool games stay out of training either way.
python scripts/make_splits.py [--db experiments/strength/results/first/data.sqlite] [--out experiments/stylometry/results]
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.stylometry.scale_data import RANKS  # noqa: E402   ten strata: D C B A 1D-6D

NEEDED = 120


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--db', default='experiments/strength/results/first/data.sqlite')
    p.add_argument('--out', default='experiments/stylometry/results')
    p.add_argument('--final-per-rank', type=int, default=40)
    p.add_argument('--validation-per-rank', type=int, default=20)
    args = p.parse_args()
    db = sqlite3.connect(f'file:{args.db}?mode=ro', uri=True)
    owners, conflicts, players = {}, set(), defaultdict(dict)
    for pid, h, color, error, rank in db.execute(
            'SELECT player_id,sequence_hash,color,parse_error,rank FROM games NOT INDEXED'):
        if error or not h or color != 'B':
            continue
        if h in owners and owners[h] != pid:
            conflicts.add(h)
        owners[h] = pid
        players[pid].setdefault(h, rank)
    by_rank = defaultdict(list)
    for pid, games in players.items():
        kept = [r for h, r in games.items() if h not in conflicts]
        if len(kept) >= NEEDED:
            rank = sorted(Counter(kept).items(), key=lambda x: (-x[1], x[0]))[0][0]
            by_rank[rank].append(pid)
    ranks = RANKS
    print('eligible players per rank:', {r: len(by_rank[r]) for r in ranks})

    def pick(seed, per_rank, taken):
        rng, out = random.Random(seed), []
        for r in ranks:
            pool = sorted(pid for pid in by_rank[r] if pid not in taken)
            if len(pool) < per_rank:
                raise ValueError(f'only {len(pool)} eligible players in {r}')
            out += [{'player_id': pid, 'stratum': r} for pid in rng.sample(pool, per_rank)]
        rng.shuffle(out)
        return out

    final = pick(20261102, args.final_per_rank, set())
    validation = pick(20261103, args.validation_per_rank, {p['player_id'] for p in final})
    for sub, key, rows in (('scale400', 'players', final), ('big1', 'validation', validation)):
        path = Path(args.out)/sub/'plan.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({key: rows}, indent=1), encoding='utf-8')
        print(f'{path}: {len(rows)} players')


if __name__ == '__main__':
    main()
