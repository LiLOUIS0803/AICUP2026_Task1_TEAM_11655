"""Per-move SE-infinity features (first 64 own moves) for training a sequence model that uses them.

Each set is saved as results/both2/semove/{set}_scalars.npy [G, 64, 5] and {set}_trunk.npy [G, 64, 256] (float16),
plus {set}_index.npy: token indices (train, local) or row order (official, questions; same order as both_se).
Move k matches token column k: both count the player's own moves, passes included.
python -m experiments.stylometry.both_semove [--sets train local official questions] [--players 3000 --games 16]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import random
import sqlite3
import time

import numpy as np
import torch
import torch.nn.functional as F

from .both_se import Runner, official_games, own_positions, question_games
from .both_data import all_records

# SEMOVE_DIR points every reader and writer at another feature directory (e.g. features of a fine-tuned trunk)
OUT = Path(os.environ.get('SEMOVE_DIR', 'experiments/stylometry/results/both2/semove'))
CONFIG = 'experiments/stylometry/both2.json'
K = 64


class MoveRunner(Runner):
    @torch.inference_mode()
    def __call__(self, states, white, moves):
        from experiments.paper_strength.official import encode_native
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
        return scalars.half().cpu().numpy(), x.mean((2, 3)).half().cpu().numpy()


class PointRunner(MoveRunner):
    """Same scalars; the 256-d vector is the trunk feature at the played move's cell (zeros for a pass)
    instead of the board average: what was chosen in this position, not which position was met."""
    @torch.inference_mode()
    def __call__(self, states, white, moves):
        from experiments.paper_strength.official import encode_native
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
        cell = m.clamp(max=360)  # network orientation: row = m // 19 (from the bottom), col = m % 19
        point = x[torch.arange(len(x), device='cuda'), :, cell//19, cell % 19]
        point = point*(m < 361)[:, None]
        return scalars.half().cpu().numpy(), point.half().cpu().numpy()


XFEATS = ['opp', 'top', 'mid6', 'mid13', 'nb3']


class ExtraRunner(Runner):
    """Further 256-d per-move blocks from the same forward pass (network orientation: row = index // 19 from
    the bottom): opp = final trunk at the opponent's previous move, top = final trunk at SE-infinity's preferred
    point, mid6 / mid13 = trunk after blocks 6 / 13 at the played cell, nb3 = 3x3 mean of the final trunk around
    the played cell. A block is zero when its cell does not exist (pass, no previous move)."""
    @torch.inference_mode()
    def __call__(self, states, white, moves):
        from experiments.paper_strength.official import encode_native
        n = self.net
        x = encode_native(states, white, 'cuda').half()
        boards = torch.as_tensor(np.ascontiguousarray(states[:, :2]), device='cuda')
        x = F.relu(n.bn(n.conv(x)))
        mids = {}
        for i in range(n.get_num_blocks()):
            x = getattr(n.residual_blocks, str(i))(x)
            if i in (6, 13):
                mids[i] = x
        ar = torch.arange(len(x), device='cuda')
        m = torch.as_tensor(moves.astype(np.int64), device='cuda')

        def at(fmap, cell, ok):
            return (fmap[ar, :, cell//19, cell % 19]*ok[:, None]).half().cpu().numpy()

        played, real = m.clamp(max=360), m < 361
        # the stone present now but absent one ply earlier is the opponent's last move (rows flipped to network order)
        added = ((boards[:, 0] != 0) & (boards[:, 1] == 0)).flip(1).flatten(1)
        opp_cell, one = added.float().argmax(1), added.sum(1) == 1
        top = n.policy(x).float().argmax(1)
        near = F.avg_pool2d(x.float(), 3, stride=1, padding=1, count_include_pad=False)
        return {'opp': at(x, opp_cell, one), 'top': at(x, top.clamp(max=360), top < 361),
                'mid6': at(mids[6], played, real), 'mid13': at(mids[13], played, real), 'nb3': at(near, played, real)}


def extract_extra(name, games, index, workers=None, batch=None):
    """Writes {name}_x_{feat}.npy [G, 64, 256] for every XFEATS block and {name}_x_index.npy when complete."""
    workers, batch = workers or WORKERS, batch or BATCH
    done = OUT/f'{name}_x_index.npy'
    if done.exists():
        return
    out = {f: np.lib.format.open_memmap(OUT/f'{name}_x_{f}.npy', 'w+', np.float16, (len(games), K, 256)) for f in XFEATS}
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))
    runner = ExtraRunner()
    started, buf = time.perf_counter(), []

    def flush():
        buf[:] = [b for b in buf if len(b[2])]
        if not buf:
            return
        r = runner(np.concatenate([b[1] for b in buf]), np.concatenate([np.full(len(b[2]), b[3]) for b in buf]),
                   np.concatenate([b[2] for b in buf]))
        o = 0
        for g, _, mv, _ in buf:
            for f in XFEATS:
                out[f][g, :len(mv)] = r[f][o:o+len(mv)]
            o += len(mv)
        buf.clear()

    with pool:
        tasks = [(s, c, K) for s, c in games]
        pending = pool.map(own_positions, tasks[:512], chunksize=16)
        for lo in range(0, len(tasks), 512):
            current = pending
            if lo+512 < len(tasks):
                pending = pool.map(own_positions, tasks[lo+512:lo+1024], chunksize=16)
            for g, (states, moves) in enumerate(current, lo):
                buf.append((g, states, moves, games[g][1] == 'W'))
                if sum(len(b[2]) for b in buf) >= batch:
                    flush()
            flush()
            if (lo//512) % 16 == 0:
                print(f'{name}_x {min(lo+512, len(tasks))}/{len(tasks)} {time.perf_counter()-started:.0f}s', flush=True)
    for a in out.values():
        a.flush()
    np.save(done, np.asarray(index))
    print(f'{name}_x done {len(games)} games {time.perf_counter()-started:.0f}s', flush=True)


WORKERS = int(os.environ.get('SEMOVE_WORKERS', 8))
BATCH = int(os.environ.get('SEMOVE_BATCH', 1024))


def extract(name, games, index, workers=None, batch=None, skip=0, runner_cls=MoveRunner):
    """Resumable: progress (games completed, a multiple of the 512-game chunk) is saved every 8 chunks."""
    workers, batch = workers or WORKERS, batch or BATCH
    OUT.mkdir(parents=True, exist_ok=True)
    done, progress = OUT/f'{name}_index.npy', OUT/f'{name}_progress.npy'
    if done.exists():
        return
    shape = (len(games), K)
    if progress.exists():
        scal = np.load(OUT/f'{name}_scalars.npy', mmap_mode='r+')
        trunk = np.load(OUT/f'{name}_trunk.npy', mmap_mode='r+')
        first = int(np.load(progress))
        if scal.shape[:2] != shape:
            raise ValueError('Partial extraction has a different game list')
    else:
        scal = np.lib.format.open_memmap(OUT/f'{name}_scalars.npy', 'w+', np.float16, (*shape, 5))
        trunk = np.lib.format.open_memmap(OUT/f'{name}_trunk.npy', 'w+', np.float16, (*shape, 256))
        scal[:] = np.nan; first = 0
    # Board replay workers are spawned before CUDA is initialised in this process.
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))
    runner = runner_cls()
    started, buf = time.perf_counter(), []

    def flush():
        buf[:] = [b for b in buf if len(b[2])]
        if not buf:
            return
        s, t = runner(np.concatenate([b[1] for b in buf]), np.concatenate([np.full(len(b[2]), b[3]) for b in buf]),
                      np.concatenate([b[2] for b in buf]))
        o = 0
        for g, _, mv, _ in buf:
            scal[g, :len(mv)], trunk[g, :len(mv)] = s[o:o+len(mv)], t[o:o+len(mv)]
            o += len(mv)
        buf.clear()

    with pool:
        tasks = [(s, c, K+skip, skip) for s, c in games]
        starts = list(range(first, len(tasks), 512))
        # Executor.map submits eagerly, so the next chunk's board replay overlaps this chunk's GPU work;
        # at most two chunks of positions are held in memory.
        pending = pool.map(own_positions, tasks[first:first+512], chunksize=16)
        for lo in starts:
            current = pending
            if lo+512 < len(tasks):
                pending = pool.map(own_positions, tasks[lo+512:lo+1024], chunksize=16)
            for g, (states, moves) in enumerate(current, lo):
                buf.append((g, states, moves, games[g][1] == 'W'))
                if sum(len(b[2]) for b in buf) >= batch:
                    flush()
            if buf:
                flush()
            if (lo//512) % 8 == 0:
                scal.flush(); trunk.flush(); np.save(progress, lo+512)
                print(f'{name} {min(lo+512, len(tasks))}/{len(tasks)} {time.perf_counter()-started:.0f}s', flush=True)
    scal.flush(); trunk.flush()
    np.save(done, np.asarray(index))
    progress.unlink(missing_ok=True)
    print(f'{name} done {len(games)} games {time.perf_counter()-started:.0f}s', flush=True)


def plan_games(indices):
    config = json.loads(Path(CONFIG).read_text())
    records = all_records(json.loads((Path(config['output_dir'])/'plan.json').read_text()))
    db = sqlite3.connect(f"file:{config['source_db']}?mode=ro", uri=True)
    out = []
    for i in indices:
        r = records[i]
        uid, sgf = db.execute('SELECT uid,sgf FROM games WHERE rowid=?', (r['rowid'],)).fetchone()
        if uid != r['uid']:
            raise ValueError('Source row changed')
        out.append((sgf, r['color']))
    return out


def train_indices(players, games, seed=20261112, exclude=()):
    """Token indices of `games` random games for `players` random training players with enough games."""
    config = json.loads(Path(CONFIG).read_text())
    plan = json.loads((Path(config['output_dir'])/'plan.json').read_text())
    with np.load(Path(config['output_dir'])/'tokens.npz') as a:
        ok = a['ok']
    cursor, groups = 0, []
    for p in plan['train']:
        idx = np.arange(cursor, cursor+len(p['games'])); cursor += len(p['games'])
        idx = idx[ok[idx]]
        if len(idx) >= games and not np.isin(idx, exclude).any():
            groups.append(idx)
    rng = random.Random(seed)
    chosen = rng.sample(range(len(groups)), players)
    return np.concatenate([np.sort(rng.sample(list(groups[j]), games)) for j in sorted(chosen)])


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--sets', nargs='+', default=['local', 'official', 'questions', 'train'])
    parser.add_argument('--players', type=int, default=2000)
    parser.add_argument('--games', type=int, default=16)
    parser.add_argument('--late', action='store_true', help='own moves 64-127 instead of 0-63; sets get a _late suffix')
    parser.add_argument('--extra', action='store_true',
                        help='extra per-move blocks (XFEATS) for own moves 0-63 of existing sets')
    parser.add_argument('--point', action='store_true',
                        help='move-cell trunk features of existing sets (_pt suffix; with --late moves 64-127, _late_pt)')
    args = parser.parse_args()
    if args.extra:
        for name in args.sets:
            idx = np.load(OUT/f'{name}_index.npy')
            games = (plan_games(idx) if name in ('train', 'train2', 'all', 'local')
                     else official_games() if name == 'official' else question_games())
            extract_extra(name, games, idx)
        return
    if args.point:
        for name in args.sets:
            idx = np.load(OUT/f'{name}_index.npy')
            games = (plan_games(idx) if name in ('train', 'train2', 'all', 'local')
                     else official_games() if name == 'official' else question_games())
            extract(name+('_late_pt' if args.late else '_pt'), games, idx, skip=K if args.late else 0,
                    runner_cls=PointRunner)
        return
    if args.late:
        # Same rows as the existing early sets; slot k holds own move 64+k.
        for name in args.sets:
            idx = np.load(OUT/f'{name}_index.npy')
            games = (plan_games(idx) if name in ('train', 'train2', 'all', 'local')
                     else official_games() if name == 'official' else question_games())
            extract(name+'_late', games, idx, skip=K)
        return
    for name in args.sets:
        if name == 'train':
            idx = train_indices(args.players, args.games)
            extract('train', plan_games(idx), idx)
        elif name == 'train2':
            # further players, disjoint from the first training set
            idx = train_indices(args.players, args.games, seed=20261113, exclude=np.load(OUT/'train_index.npy'))
            extract('train2', plan_games(idx), idx)
        elif name == 'all':
            # every usable game of every training player
            config = json.loads(Path(CONFIG).read_text())
            with np.load(Path(config['output_dir'])/'tokens.npz') as a:
                ok = a['ok']
            n_train = sum(len(p['games']) for p in json.loads((Path(config['output_dir'])/'plan.json').read_text())['train'])
            idx = np.flatnonzero(ok[:n_train])
            extract('all', plan_games(idx), idx)
        elif name == 'local':
            idx = np.load('experiments/stylometry/results/both2/se/local_index.npy')
            extract('local', plan_games(idx), idx)
        elif name == 'official':
            g = official_games(); extract('official', g, np.arange(len(g)))
        else:
            g = question_games(); extract('questions', g, np.arange(len(g)))


if __name__ == '__main__':
    main()
