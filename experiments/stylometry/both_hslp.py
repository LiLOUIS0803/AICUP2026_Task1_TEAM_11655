"""HumanSL profile blocks at full scale, stored compressed next to the played-cell block.

For every position both_hsl has already written to HSL_DIR (semove_hslf: {set}[_late]_pt_trunk.npy, the final trunk
at the played cell under the fixed 1d profile) the network runs again with both players declared 9d and 10k
(both_hslx.PROFILES); the difference of each played-cell vector to the stored 1d one is projected on its leading
HSLP_DIMS (64) principal directions (both_hslpca, results/both2/hsl_profile_pca.npz). Output per set:
{set}[_late]_x_prof.npy [G, 64, 2 * HSLP_DIMS] float16 and {set}[_late]_x_index.npy, read by both_setrain as the
arm {"se_input": "pt+prof", "se_block": 384, "se_dim": 5 + 384 + 2 * HSLP_DIMS}. Resumable.
The first batch of every set recomputes the 1d cell and compares it with the stored rows (row alignment check).
HSL_DIR=experiments/stylometry/results/both2/semove_hslf python -m experiments.stylometry.both_hslp \
    --sets official questions local all [--late]

Other rank profiles (pilot of more profiles): HSLP_PROFILES="p0:0,d5:5,k5:14,k20:29" (name:inverse rank),
HSLP_NAME=rank (output {set}_x_rank.npy, done marker {set}_x_rank_done.npy; {set}_x_index.npy is written if missing)
and HSLP_BASIS=<npz>; --fit SET GAMES first fits that basis (uncentred second moments of profile - 1d cell over the
first GAMES games of SET, as both_hslpca.fit).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import shutil
import time

import numpy as np
import torch

from . import both_hsl as H
from pathlib import Path

from .both_hslpca import BASIS as PROF_BASIS
from .both_hslx import PROFILES as PROF_PROFILES, meta_rows

OUT = H.OUT
DIMS = int(os.environ.get('HSLP_DIMS', 64))
P = H.N*H.N
NAME = os.environ.get('HSLP_NAME', 'prof')
PROFILES = ({k: int(v) for k, v in (p.split(':') for p in os.environ['HSLP_PROFILES'].split(','))}
            if os.environ.get('HSLP_PROFILES') else PROF_PROFILES)
BASIS = Path(os.environ.get('HSLP_BASIS', PROF_BASIS))
if NAME == 'prof' and (PROFILES != PROF_PROFILES or BASIS != Path(PROF_BASIS)):
    raise SystemExit('HSLP_NAME=prof is reserved for the 9d / 10k block')


@torch.no_grad()
def cells(model, bins, globs, tables, white, played, device, amp=True, ex=None):
    """Played-cell vectors [k, len(tables), 384] (on the device) for up to SLICE positions under each metadata
    table; the batch is padded by repetition so the compiled model keeps one shape. With HSLP_NAME=ex the vector is
    instead the policy-weighted mean of the final trunk over the board (both_hslx's ex_trunk: the cell the network
    expects from a player of that profile), zeroed for a pass like the played cell."""
    from model_pytorch import ExtraOutputs
    k = len(played)
    rows = np.arange(H.SLICE) % k if k < H.SLICE else np.arange(k)
    x = torch.as_tensor(bins[rows], device=device).float().contiguous(memory_format=torch.channels_last)
    g = torch.as_tensor(globs[rows], device=device)
    idx = torch.as_tensor(np.asarray(played, np.int64)[rows], device=device)
    pick = idx.clamp(max=P-1)[:, None, None].expand(-1, H.C, 1)
    out = []
    for table in tables:
        extra = ExtraOutputs(['trunkfinal'])
        with torch.autocast('cuda', dtype=H.AMP, enabled=amp):
            res = model(x, g, input_meta=torch.as_tensor(table[white[rows]], device=device), extra_outputs=extra)
        flat = extra.returned['trunkfinal'].float().flatten(2)
        if (NAME == 'ex') if ex is None else ex:
            policy = torch.softmax(res[0][0][:, 0].float()[:, :P], 1)
            out.append(torch.einsum('kcp,kp->kc', flat, policy)*(idx < P)[:, None])
        else:
            out.append(flat.gather(2, pick)[:, :, 0]*(idx < P)[:, None])
    out = torch.stack(out, 1)[:k]
    if amp and not bool(torch.isfinite(out).all()):   # half-precision overflow
        return cells(model, bins, globs, tables, white, played, device, False, ex)
    return out


def extract(name, pool, model, tables, main, proj, device, late=False):
    source, skip = name, H.K if late else 0
    stem = f'{name}_late' if late else name
    if NAME == 'prof':
        done, progress = OUT/f'{stem}_x_index.npy', OUT/f'{stem}_x_progress.npy'
    else:
        done, progress = OUT/f'{stem}_x_{NAME}_done.npy', OUT/f'{stem}_x_{NAME}_progress.npy'
    if done.exists():
        return
    games, index = H.set_games(source)
    stored = np.load(OUT/f'{stem}_pt_trunk.npy', mmap_mode='r')
    if len(stored) != len(games) or not np.array_equal(np.load(OUT/f'{stem}_index.npy'), np.asarray(index)):
        raise ValueError(f'{stem}: the stored played-cell block has another game list')
    width = sum(p.shape[1] for p in proj)
    if progress.exists():
        arr = np.load(OUT/f'{stem}_x_{NAME}.npy', mmap_mode='r+')
        first = int(np.load(progress))
        if arr.shape != (len(games), H.K, width):
            raise ValueError('Partial extraction has another shape')
    else:
        arr = np.lib.format.open_memmap(OUT/f'{stem}_x_{NAME}.npy', 'w+', np.float16, (len(games), H.K, width))
        first = 0
    started, buf, positions, checked = time.perf_counter(), [], 0, []

    def flush():
        if not buf:
            return
        bins = H.unpack(np.concatenate([b[1] for b in buf]))
        globs, played = np.concatenate([b[2] for b in buf]), np.concatenate([b[3] for b in buf])
        white = np.concatenate([np.full(len(b[3]), b[4]) for b in buf])
        base = torch.as_tensor(np.concatenate([np.asarray(stored[g, :len(mv)], np.float32) for g, _, _, mv, _ in buf]),
                               device=device)
        if not checked:   # rows must be the ones both_hsl stored
            again = cells(model, bins[:H.SLICE], globs[:H.SLICE], [main], white[:H.SLICE], played[:H.SLICE], device,
                          ex=False)[:, 0]
            ref = base[:len(again)]
            keep = ref.abs().sum(1) > 0
            cos = float(torch.nn.functional.cosine_similarity(again[keep], ref[keep], dim=1).mean())
            checked.append(cos)
            print(f'{stem}: cosine of the recomputed 1d cell to the stored rows {cos:.5f}', flush=True)
            if cos < .999:
                raise SystemExit(f'{stem}: the stored rows do not match these positions')
        v = torch.cat([cells(model, bins[lo:lo+H.SLICE], globs[lo:lo+H.SLICE], tables, white[lo:lo+H.SLICE],
                             played[lo:lo+H.SLICE], device) for lo in range(0, len(played), H.SLICE)])
        red = torch.cat([(v[:, i]-base)@p for i, p in enumerate(proj)], 1).half().cpu().numpy()
        o = 0
        for g, _, _, mv, _ in buf:
            k = len(mv)
            arr[g, :k] = red[o:o+k]
            o += k
        buf.clear()

    tasks = [(s, c, skip+H.K, skip) for s, c in games]
    pending = pool.map(H.game_inputs, tasks[first:first+512], chunksize=8)
    for lo in range(first, len(tasks), 512):
        current = pending
        if lo+512 < len(tasks):
            pending = pool.map(H.game_inputs, tasks[lo+512:lo+1024], chunksize=8)
        for g, (bins, globs, played, expected) in enumerate(current, lo):
            positions += len(played)
            if len(played):
                buf.append((g, bins, globs, played, int(games[g][1] == 'W')))
            if sum(len(b[3]) for b in buf) >= H.BATCH:
                flush()
        flush()
        if (lo//512) % 8 == 0:
            arr.flush()
            np.save(progress, lo+512)
            t = time.perf_counter()-started
            print(f'{stem} {min(lo+512, len(tasks))}/{len(tasks)} {t:.0f}s {positions/t:.0f} positions/s', flush=True)
            if shutil.disk_usage(OUT).free < H.RESERVE*2**30 and lo+512 < len(tasks):
                raise SystemExit(f'{stem}: paused at {lo+512} games, under {H.RESERVE:g} GiB free (rerun to resume)')
    arr.flush()
    x_index = OUT/f'{stem}_x_index.npy'
    if NAME != 'prof':
        if x_index.exists() and not np.array_equal(np.load(x_index), np.asarray(index)):
            raise ValueError(f'{x_index}: another game list')
        if not x_index.exists():
            np.save(x_index, np.asarray(index))
    np.save(done, np.asarray(index))
    progress.unlink(missing_ok=True)
    print(f'{stem} done {len(games)} games {time.perf_counter()-started:.0f}s', flush=True)


def fit(name, n_games, pool, model, tables, device):
    """Basis for PROFILES: leading eigenvectors of the uncentred second moment of (profile cell - stored 1d cell)
    over own moves 0-63 of the first n_games games of a set -> BASIS ({profile: [384, 128]})."""
    games, index = H.set_games(name)
    stored = np.load(OUT/f'{name}_pt_trunk.npy', mmap_mode='r')
    if len(stored) != len(games) or not np.array_equal(np.load(OUT/f'{name}_index.npy'), np.asarray(index)):
        raise ValueError(f'{name}: the stored played-cell block has another game list')
    tasks = [(s, c, H.K, 0) for s, c in games[:n_games]]
    moments = torch.zeros(len(tables), H.C, H.C, dtype=torch.float64, device=device)
    norms = torch.zeros(2, dtype=torch.float64, device=device)
    count, buf = 0, []

    def flush():
        nonlocal count
        if not buf:
            return
        bins = H.unpack(np.concatenate([b[1] for b in buf]))
        globs, played = np.concatenate([b[2] for b in buf]), np.concatenate([b[3] for b in buf])
        white = np.concatenate([np.full(len(b[3]), int(games[b[0]][1] == 'W')) for b in buf])
        base = torch.as_tensor(np.concatenate([np.asarray(stored[b[0], :len(b[3])], np.float32) for b in buf]),
                               device=device)
        buf.clear()
        v = torch.cat([cells(model, bins[lo:lo+H.SLICE], globs[lo:lo+H.SLICE], tables, white[lo:lo+H.SLICE],
                             played[lo:lo+H.SLICE], device) for lo in range(0, len(played), H.SLICE)])
        keep = base.abs().sum(1) > 0
        d = (v-base[:, None])[keep].double()                         # [n, profiles, 384]
        moments.add_(torch.einsum('npc,npd->pcd', d, d))
        norms.add_(torch.stack([d.norm(dim=2).sum(), base[keep].double().norm(dim=1).sum()*len(tables)]))
        count += int(keep.sum())

    for g, (bins, globs, played, _) in enumerate(pool.map(H.game_inputs, tasks, chunksize=8)):
        if len(played):
            buf.append((g, bins, globs, played))
        if sum(len(b[3]) for b in buf) >= H.BATCH:
            flush()
    flush()
    out = {}
    for i, p in enumerate(PROFILES):
        w, vec = torch.linalg.eigh(moments[i]/count)
        w, vec = w.flip(0), vec.flip(1)
        share = (w.cumsum(0)/w.sum()).cpu().numpy()
        print(f'{p}: {count} positions, energy kept by 16 / 32 / 64 / 128 directions '
              + ' / '.join(f'{share[k-1]:.3f}' for k in (16, 32, 64, 128)), flush=True)
        out[p] = vec[:, :128].float().cpu().numpy()
    print(f'|difference| / |cell| over all profiles {float(norms[0]/norms[1]):.3f}', flush=True)
    np.savez(BASIS, **out)
    print('wrote', BASIS, flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--sets', nargs='+', default=[])
    parser.add_argument('--late', action='store_true', help='own moves 64-127 ({set}_late_* files)')
    parser.add_argument('--fit', nargs=2, metavar=('SET', 'GAMES'))
    args = parser.parse_args()
    with ProcessPoolExecutor(H.WORKERS, mp_context=multiprocessing.get_context('spawn')) as pool:
        device = torch.device('cuda')
        model = H.compiled(H.load_model(device)) if os.environ.get('HSL_COMPILE', '1') == '1' else H.load_model(device)
        tables = [meta_rows(rank) for rank in PROFILES.values()]
        if args.fit and not BASIS.exists():
            fit(args.fit[0], int(args.fit[1]), pool, model, tables, device)
        basis = np.load(BASIS)
        if list(basis.keys()) != list(PROFILES):
            raise ValueError(f'{BASIS}: profiles {list(basis.keys())}, expected {list(PROFILES)}')
        proj = [torch.as_tensor(basis[name][:, :DIMS], device=device) for name in PROFILES]
        for name in args.sets:
            extract(name, pool, model, tables, H.meta_rows(), proj, device, args.late)


if __name__ == '__main__':
    main()
