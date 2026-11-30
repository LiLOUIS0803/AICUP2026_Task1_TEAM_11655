"""SE-infinity (pretrained 20-block Go net) features for the player's own moves in each game.

Per game: per-move scalars for up to `max_own` own moves (log p(played), log1p rank of played move,
policy entropy, strength score, value) and the mean pooled trunk vector (256). Cached under results/both2/se/.
python -m experiments.stylometry.both_se [--sets local official questions]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from experiments.strength.go import parse_sgf, point  # also puts the vendored sgfmill on sys.path
from experiments.paper_strength.official import encode_native
from sgfmill import boards  # noqa: E402

MODEL = 'tools/strength-estimator/se_infty_go.pt'
OUT = Path('experiments/stylometry/results/both2/se')
TESTS = Path('task1/tests_v2/tests')
SCALARS = ['logp', 'rank', 'entropy', 'score', 'value']


def own_positions(task):
    """Eight-board histories (top-left, newest first) before the player's own moves skip..max_own-1.

    task = (sgf, color, max_own[, skip]); with skip > 0 a game with too few own moves yields empty arrays.
    """
    sgf, color, max_own = task[:3]
    skip = task[3] if len(task) > 3 else 0
    game = parse_sgf(sgf)
    board = boards.Board(game.size)
    board.apply_setup([point(m, game.size) for c, m in game.initial if c == 'B'],
                      [point(m, game.size) for c, m in game.initial if c == 'W'], [])
    past, states, moves, own = [], [], [], 0
    for c, move in game.moves:
        a = np.zeros((19, 19), dtype=np.uint8)
        for col, (r, k) in board.list_occupied_points():
            a[18-r, k] = 1 if col == 'b' else 2
        past.insert(0, a)
        past = past[:8]
        p = point(move, game.size)
        if c == color:
            if own >= skip:
                states.append(np.stack(past+[np.zeros_like(a)]*(8-len(past))))
                moves.append(361 if p is None else p[0]*19+p[1])  # MiniZero index: bottom-left origin
            own += 1
            if own == max_own:
                break
        if p is not None:
            board.play(*p, c.lower())
    if not states:
        if skip:
            return np.zeros((0, 8, 19, 19), np.uint8), np.zeros(0, np.int16)
        raise ValueError('No own moves')
    return np.stack(states), np.asarray(moves, dtype=np.int16)


class Runner:
    def __init__(self):
        self.net = torch.jit.load(MODEL, map_location='cuda').float().eval()
        # SE_BLOCKS=<both_seft checkpoint>: its fine-tuned residual blocks replace the released ones
        blocks = os.environ.get('SE_BLOCKS')
        if blocks:
            state = torch.load(blocks, map_location='cpu', weights_only=False)
            for i, block in state['se_blocks'].items():
                getattr(self.net.residual_blocks, str(i)).load_state_dict(block)
            print(f"SE blocks {sorted(state['se_blocks'])} from {blocks} (step {state['step']})", flush=True)
        self.net.half()

    @torch.inference_mode()
    def __call__(self, states, white, moves):
        n = self.net
        x = encode_native(states, white, 'cuda').half()
        x = F.relu(n.bn(n.conv(x)))
        for i in range(n.get_num_blocks()):
            x = getattr(n.residual_blocks, str(i))(x)
        logp = F.log_softmax(n.policy(x).float(), 1)
        m = torch.as_tensor(moves.astype(np.int64), device='cuda')
        played = logp.gather(1, m[:, None])[:, 0]
        rank = (logp > played[:, None]).sum(1).float()
        entropy = -(logp.exp()*logp).sum(1)
        score = n.score(x).float()[:, 0]
        value = n.value(x).float().reshape(len(x), -1)[:, 0]
        scalars = torch.stack([played, torch.log1p(rank), entropy, score, value], 1)
        return scalars.cpu().numpy(), x.float().mean((2, 3)).cpu().numpy()


def extract(name, games, max_own=128, workers=8, batch=1024):
    """games: list of (sgf, color). Saves scalars [G, max_own, 5] (NaN pad), counts and trunk [G, 256]."""
    path = OUT/f'{name}.npz'
    if path.exists():
        return path
    OUT.mkdir(parents=True, exist_ok=True)
    runner = Runner()
    scal = np.full((len(games), max_own, len(SCALARS)), np.nan, dtype=np.float32)
    trunk = np.zeros((len(games), 256), dtype=np.float32)
    count = np.zeros(len(games), dtype=np.int16)
    started = time.perf_counter()
    buf = []

    def flush():
        states = np.concatenate([b[1] for b in buf])
        moves = np.concatenate([b[2] for b in buf])
        white = np.concatenate([np.full(len(b[2]), b[3]) for b in buf])
        s, t = runner(states, white, moves)
        o = 0
        for g, _, mv, _ in buf:
            k = len(mv)
            scal[g, :k], trunk[g], count[g] = s[o:o+k], t[o:o+k].mean(0), k
            o += k
        buf.clear()

    with ProcessPoolExecutor(workers) as pool:
        tasks = [(s, c, max_own) for s, c in games]
        # Bounded chunks: pool.map buffers every finished result, which exhausted RAM on 8k games.
        for lo in range(0, len(tasks), 512):
            for g, (states, moves) in enumerate(pool.map(own_positions, tasks[lo:lo+512], chunksize=16), lo):
                buf.append((g, states, moves, games[g][1] == 'W'))
                if sum(len(b[2]) for b in buf) >= batch:
                    flush()
            print(f'{name} {min(lo+512, len(tasks))}/{len(games)} games {time.perf_counter()-started:.0f}s', flush=True)
        if buf:
            flush()
    np.savez(path, scalars=scal, count=count, trunk=trunk)
    print(f'{name} done {len(games)} games {time.perf_counter()-started:.0f}s', flush=True)
    return path


def local_games(config_path='experiments/stylometry/both2.json'):
    """(index in the both2 token order, sgf, color) for every local held-out pool game."""
    from .both_data import all_records
    config = json.loads(Path(config_path).read_text())
    plan = json.loads((Path(config['output_dir'])/'plan.json').read_text())
    records = all_records(plan)
    start = sum(len(p['games']) for p in plan['train'])
    db = sqlite3.connect(f"file:{config['source_db']}?mode=ro", uri=True)
    out = []
    for i in range(start, len(records)):
        r = records[i]
        uid, sgf = db.execute('SELECT uid,sgf FROM games WHERE rowid=?', (r['rowid'],)).fetchone()
        if uid != r['uid']:
            raise ValueError('Source row changed')
        out.append((i, sgf, r['color']))
    return out


def official_games():
    """Candidate games in official_tokens order (candidates2 public, then private)."""
    frames = [pd.read_csv(TESTS/f'player_identification_candidates2_{s}.csv', keep_default_na=False)
              for s in ('public', 'private')]
    df = pd.concat(frames)
    return list(zip(df['sgf_content'], df['color']))


def question_games():
    """Question games in file order: test2 public then private, row by row, sgf_1..sgf_n."""
    out = []
    for split in ('public', 'private'):
        q = pd.read_csv(TESTS/f'player_identification_test2_{split}.csv', keep_default_na=False)
        for _, row in q.iterrows():
            for k in range(1, int(row['num_games'])+1):
                out.append((row[f'sgf_{k}'], row[f'color_{k}']))
    return out


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--sets', nargs='+', default=['local', 'official', 'questions'])
    args = parser.parse_args()
    for name in args.sets:
        if name == 'local':
            rows = local_games()
            OUT.mkdir(parents=True, exist_ok=True)
            np.save(OUT/'local_index.npy', np.asarray([r[0] for r in rows]))
            extract('local', [(s, c) for _, s, c in rows])
        elif name == 'official':
            extract('official', official_games())
        else:
            extract('questions', question_games())


if __name__ == '__main__':
    main()
