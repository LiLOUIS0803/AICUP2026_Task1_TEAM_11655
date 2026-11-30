"""More training identities for a final fit: labelled games the locked plan leaves out.
  held : games of the held-out `final` players that are not in the local pool (its candidates / questions)
  excl : the players of the two early pilot manifests, which the plan excludes
  orig : the original Task 1 candidates (100 black games each)
The `validation` players stay held out, so the validation pool remains a new-player test; the `final` pool
does not once these players are trained on.

`build` writes results/both2/more.npz (tokens [n, 5, 128], player group ids, source rows); `extract` writes the
SE feature set `more` (moves 0-63 and 64-127, board-mean and move-cell blocks) from one forward pass per position.
python -m experiments.stylometry.both_more [--no-extract]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .both_data import side_tokens
from .both_se import Runner, own_positions
from .both_semove import OUT as SEM
from .both_train import EXTRA, TESTS, extra_players
from .scale_data import read

CONFIG = 'experiments/stylometry/both2.json'
K = 64


def _tok(task):
    sgf, h, color, config = task
    try:
        return side_tokens(sgf, h, color, config)
    except ValueError:
        return None


def build(config, name='more'):
    """name 'more': final players + excluded pilot players + original candidates. name 'more_val': the validation
    players (games outside the local pool) for a last fit that keeps no new-player validation."""
    path = Path(config['output_dir'])/f'{name}.npz'
    if path.exists():
        return path
    if name not in ('more', 'more_val'):
        raise ValueError(f'Unknown extra set {name}')
    plan = read(Path(config['output_dir'])/'plan.json')
    pool_rows = {g['rowid'] for pool in plan['pools'].values()
                 for part in (pool['candidates'], pool['questions']) for p in part for g in p['games']}
    trained = {p['player_id'] for p in plan['train']}
    if name == 'more':
        final = [p['player_id'] for p in plan['pools']['final']['candidates']]
        excluded = sorted({p['player_id'] for f in config['exclude_manifests'] for group in read(f)['splits'].values() for p in group})
        wanted = [*final, *excluded]
    else:
        final, excluded = [p['player_id'] for p in plan['pools']['validation']['candidates']], []
        wanted = list(final)
    if trained & set(wanted) or len(set(wanted)) != len(wanted):
        raise ValueError('extra players overlap the training plan')
    db = sqlite3.connect(f"file:{config['source_db']}?mode=ro", uri=True)
    tasks, player, rows, colors = [], [], [], []
    for gid, pid in enumerate(wanted):
        seen = {}
        for rowid, h, color, error, sgf in db.execute(
                'SELECT rowid,sequence_hash,color,parse_error,sgf FROM games INDEXED BY idx_player WHERE player_id=?',
                (pid,)):
            if error or not h or rowid in pool_rows:
                continue
            seen.setdefault((h, color), (rowid, sgf))
        for (h, color), (rowid, sgf) in sorted(seen.items()):
            tasks.append((sgf, h, color, config)); player.append(gid); rows.append(rowid); colors.append(color)
    with ProcessPoolExecutor(config['workers']) as pool:
        toks = list(pool.map(_tok, tasks, chunksize=200))
    ok = np.asarray([t is not None for t in toks])
    tokens = np.stack([t for t in toks if t is not None])
    player, rows, colors = np.asarray(player)[ok], np.asarray(rows)[ok], np.asarray(colors)[ok]
    print(f'{name}: held-out players {len(final)}, excluded {len(excluded)}: {len(tokens)} games ({int((~ok).sum())} unreadable)')
    if name == 'more':
        orig_tokens, orig_groups = extra_players(config, 'original')
    else:
        orig_tokens, orig_groups = tokens[:0], []
    orig_player = np.zeros(len(orig_tokens), np.int64)
    for i, g in enumerate(orig_groups):
        orig_player[g] = len(wanted)+i
    np.savez(path, tokens=np.concatenate([tokens, orig_tokens]),
             player=np.concatenate([player, orig_player]),
             kind=np.concatenate([np.zeros(len(tokens), np.uint8), np.ones(len(orig_tokens), np.uint8)]),
             row=np.concatenate([rows, np.arange(len(orig_tokens))]),
             color=np.concatenate([colors, np.full(len(orig_tokens), 'B')]))
    print(f'{name}.npz: {len(tokens)+len(orig_tokens)} games, {len(wanted)+len(orig_groups)} players')
    return path


def load_more(config, name='more'):
    """tokens [n, 5, D] and per-player row lists (rows index the extra set `name`)."""
    with np.load(Path(config['output_dir'])/f'{name}.npz', allow_pickle=False) as a:
        tokens, player = a['tokens'], a['player']
    order = np.argsort(player, kind='stable')
    cuts = np.flatnonzero(np.diff(player[order]))+1
    return tokens, np.split(order, cuts)


def games(config, name='more'):
    """(sgf, color) of every row of {name}.npz, in order."""
    with np.load(Path(config['output_dir'])/f'{name}.npz', allow_pickle=False) as a:
        kind, row, color = a['kind'], a['row'], a['color']
    db = sqlite3.connect(f"file:{config['source_db']}?mode=ro", uri=True)
    orig = pd.concat([pd.read_csv(TESTS/f'player_identification_{f}.csv', keep_default_na=False)
                      for f in EXTRA['original']])['sgf_content'].to_numpy() if kind.any() else None
    out = []
    for k, r, c in zip(kind, row, color):
        sgf = orig[r] if k else db.execute('SELECT sgf FROM games WHERE rowid=?', (int(r),)).fetchone()[0]
        out.append((sgf, str(c)))
    return out


class BothRunner(Runner):
    """Scalars, board-mean trunk and move-cell trunk (as MoveRunner / PointRunner) from one forward pass."""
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
        cell = m.clamp(max=360)
        point = x[torch.arange(len(x), device='cuda'), :, cell//19, cell % 19]*(m < 361)[:, None]
        return scalars.half().cpu().numpy(), x.mean((2, 3)).half().cpu().numpy(), point.half().cpu().numpy()


def extract(config, name='more', todo=None, index=None):
    """Writes {name}[_late]_scalars / _trunk / _pt_trunk and the four index files; resumable per 512 games.
    todo / index: another game list [(sgf, color)] and the index array stored for it (default: the `more` rows)."""
    done, progress = SEM/f'{name}_late_pt_index.npy', SEM/f'{name}_progress.npy'
    if done.exists():
        return
    todo = games(config) if todo is None else todo
    n = len(todo)
    stems = {(half, kind): SEM/f"{name}{'_late' if half else ''}_{kind}.npy"
             for half in (0, 1) for kind in ('scalars', 'trunk', 'pt_trunk')}
    if progress.exists():
        arrays = {k: np.load(p, mmap_mode='r+') for k, p in stems.items()}
        first = int(np.load(progress))
        if any(len(a) != n for a in arrays.values()):
            raise ValueError('Partial extraction has a different game list')
    else:
        arrays = {k: np.lib.format.open_memmap(p, 'w+', np.float16, (n, K, 5 if k[1] == 'scalars' else 256))
                  for k, p in stems.items()}
        for k, a in arrays.items():
            if k[1] == 'scalars':
                a[:] = np.nan
        first = 0
    workers, batch = int(os.environ.get('SEMOVE_WORKERS', 8)), int(os.environ.get('SEMOVE_BATCH', 1024))
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))
    runner = BothRunner()
    started, buf = time.perf_counter(), []

    def flush():
        buf[:] = [b for b in buf if len(b[2])]
        if not buf:
            return
        s, t, p = runner(np.concatenate([b[1] for b in buf]), np.concatenate([np.full(len(b[2]), b[3]) for b in buf]),
                         np.concatenate([b[2] for b in buf]))
        o = 0
        for g, _, mv, _ in buf:
            k = len(mv)
            for half, lo, hi in ((0, 0, min(k, K)), (1, K, k)):
                if hi > lo:
                    for kind, src in (('scalars', s), ('trunk', t), ('pt_trunk', p)):
                        arrays[half, kind][g, :hi-lo] = src[o+lo:o+hi]
            o += k
        buf.clear()

    with pool:
        tasks = [(s, c, 2*K) for s, c in todo]
        pending = pool.map(own_positions, tasks[first:first+512], chunksize=16)
        for lo in range(first, n, 512):
            current = pending
            if lo+512 < n:
                pending = pool.map(own_positions, tasks[lo+512:lo+1024], chunksize=16)
            for g, (states, moves) in enumerate(current, lo):
                buf.append((g, states, moves, todo[g][1] == 'W'))
                if sum(len(b[2]) for b in buf) >= batch:
                    flush()
            flush()
            if (lo//512) % 8 == 0:
                for a in arrays.values():
                    a.flush()
                np.save(progress, lo+512)
                print(f'{name} {min(lo+512, n)}/{n} {time.perf_counter()-started:.0f}s', flush=True)
    for a in arrays.values():
        a.flush()
    for stem in (name, f'{name}_pt', f'{name}_late', f'{name}_late_pt'):
        np.save(SEM/f'{stem}_index.npy', np.arange(n) if index is None else np.asarray(index))
    progress.unlink(missing_ok=True)
    print(f'{name} done {n} games {time.perf_counter()-started:.0f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--no-extract', action='store_true')
    args = parser.parse_args()
    config = read(CONFIG)
    build(config)
    if not args.no_extract:
        extract(config)


if __name__ == '__main__':
    main()
