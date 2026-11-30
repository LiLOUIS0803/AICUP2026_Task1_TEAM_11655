"""Pilot: three more HumanSL blocks per own move, to decide what the next full extraction stores.

For the positions both_hsl reads (same featurizer, same fixed 1d profile, own moves 0-63) this writes, per set, in
the both_semove layout under results/both2/semove_hslx (HSLX_DIR):
  {set}_scalars.npy [G, 64, 5], {set}_pt_trunk.npy [G, 64, 384]: as both_hsl (played cell, 1d profile);
  {set}_ex_trunk.npy: the policy-weighted mean of the final trunk over the 361 points, i.e. the cell vector the
      network expects from a 1d player; next to the played cell a model can read the move relative to its
      alternatives;
  {set}_r9_trunk.npy, {set}_w10_trunk.npy: the played-cell vector when the network is told both players are 9d /
      10k (two more forward passes).
--views builds one directory per arm (semove_hslx_pt, _ex, _r9, _w10) of links, in which the extra block is named
{set}_trunk.npy, so both_setrain reads [extra | played cell] with "se_input": "both", "se_block": 384 (the _pt
directory holds the played cell alone, "se_input": "point").
python -m experiments.stylometry.both_hslx --sets local official train train2 --views
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import multiprocessing
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import both_hsl as H

OUT = Path(os.environ.get('HSLX_DIR', 'experiments/stylometry/results/both2/semove_hslx'))
PROFILES = {'r9': 1, 'w10': 19}     # inverse rank: 1 = 9d, 9 = 1d (both_hsl's profile), 19 = 10k
BLOCKS = ('pt_trunk', 'ex_trunk', *(f'{p}_trunk' for p in PROFILES))
P = H.N*H.N


def meta_rows(inverse_rank):
    """both_hsl.meta_rows with both players at another rank: [2, 192] for Black / White to move."""
    from board import Board
    from sgfmetadata import SGFMetadata
    p = SGFMetadata(inverseBRank=inverse_rank, inverseWRank=inverse_rank, bIsHuman=True, wIsHuman=True,
                    gameIsUnrated=False, gameRatednessIsUnknown=False, tcIsUnknown=False, tcIsByoYomi=True,
                    mainTimeSeconds=300, periodTimeSeconds=10, byoYomiPeriods=5, gameDate=datetime.date(2020, 6, 1),
                    source=SGFMetadata.SOURCE_FOX)
    return np.stack([p.get_metadata_row(nextPlayer=pla, boardArea=P) for pla in (Board.BLACK, Board.WHITE)]
                    ).astype(np.float32)


@torch.no_grad()
def forward(model, bins, globs, metas, white, played, device, amp=True):
    """{block: [k, width]} for up to SLICE positions (padded by repetition: the compiled model keeps one shape).
    metas: {'main': rows of the 1d profile, 'r9': ..., 'w10': ...}; white: [k] 0 / 1 = side to move."""
    from model_pytorch import ExtraOutputs
    k = len(played)
    rows = np.arange(H.SLICE) % k if k < H.SLICE else np.arange(k)
    x = torch.as_tensor(bins[rows], device=device).float().contiguous(memory_format=torch.channels_last)
    g = torch.as_tensor(globs[rows], device=device)
    idx = torch.as_tensor(np.asarray(played, np.int64)[rows], device=device)
    on_board = (idx < P)[:, None]
    pick = idx.clamp(max=P-1)[:, None, None].expand(-1, H.C, 1)
    out = {}
    for name, table in metas.items():
        extra = ExtraOutputs(['trunkfinal'])
        with torch.autocast('cuda', dtype=H.AMP, enabled=amp):
            res = model(x, g, input_meta=torch.as_tensor(table[white[rows]], device=device), extra_outputs=extra)
        flat = extra.returned['trunkfinal'].float().flatten(2)             # [k, 384, 361]
        cell = flat.gather(2, pick)[:, :, 0]*on_board
        if name != 'main':
            out[f'{name}_trunk'] = cell
            continue
        head = res[0]
        logits = head[0][:, 0].float()                                     # main policy [k, 362]
        logp = torch.log_softmax(logits, 1)
        lp = logp.gather(1, idx[:, None])[:, 0]
        rank = (logp > lp[:, None]).sum(1)
        value = torch.softmax(head[1].float(), 1)
        out['scalars'] = torch.stack([lp, torch.log1p(rank.float()), -(logp.exp()*logp).sum(1),
                                      head[2].float()[:, 2], value[:, 0]-value[:, 1]], 1)
        out['pt_trunk'] = cell
        out['ex_trunk'] = torch.einsum('kcp,kp->kc', flat, torch.softmax(logits[:, :P], 1))
    if amp and not all(bool(torch.isfinite(v).all()) for v in out.values()):   # half-precision overflow
        return forward(model, bins, globs, metas, white, played, device, False)
    return {key: v[:k].cpu().numpy() for key, v in out.items()}


def extract(name, pool, model, metas, device):
    """Own moves 0-63 of one set; resumable like both_hsl.extract."""
    done, progress = OUT/f'{name}_index.npy', OUT/f'{name}_progress.npy'
    if done.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    games, index = H.set_games(name)
    widths = {'scalars': 5, **{b: H.C for b in BLOCKS}}
    if progress.exists():
        arr = {k: np.load(OUT/f'{name}_{k}.npy', mmap_mode='r+') for k in widths}
        first = int(np.load(progress))
        if arr['scalars'].shape[:2] != (len(games), H.K):
            raise ValueError('Partial extraction has a different game list')
    else:
        arr = {k: np.lib.format.open_memmap(OUT/f'{name}_{k}.npy', 'w+', np.float16, (len(games), H.K, w))
               for k, w in widths.items()}
        arr['scalars'][:] = np.nan; first = 0
    started, buf, short, positions = time.perf_counter(), [], 0, 0

    def flush():
        if not buf:
            return
        bins = H.unpack(np.concatenate([b[1] for b in buf]))
        globs, played = np.concatenate([b[2] for b in buf]), np.concatenate([b[3] for b in buf])
        white = np.concatenate([np.full(len(b[3]), b[4]) for b in buf])
        parts = [forward(model, bins[lo:lo+H.SLICE], globs[lo:lo+H.SLICE], metas, white[lo:lo+H.SLICE],
                         played[lo:lo+H.SLICE], device) for lo in range(0, len(played), H.SLICE)]
        out = {k: np.concatenate([p[k] for p in parts]) for k in widths}
        o = 0
        for g, _, _, mv, _ in buf:
            k = len(mv)
            for kind, a in arr.items():
                a[g, :k] = out[kind][o:o+k]
            o += k
        buf.clear()

    tasks = [(s, c, H.K, 0) for s, c in games]
    pending = pool.map(H.game_inputs, tasks[first:first+512], chunksize=8)
    for lo in range(first, len(tasks), 512):
        current = pending
        if lo+512 < len(tasks):
            pending = pool.map(H.game_inputs, tasks[lo+512:lo+1024], chunksize=8)
        for g, (bins, globs, played, expected) in enumerate(current, lo):
            short += len(played) < expected; positions += len(played)
            if len(played):
                buf.append((g, bins, globs, played, int(games[g][1] == 'W')))
            if sum(len(b[3]) for b in buf) >= H.BATCH:
                flush()
        flush()
        if (lo//512) % 8 == 0:
            for a in arr.values():
                a.flush()
            np.save(progress, lo+512)
            t = time.perf_counter()-started
            print(f'{name} {min(lo+512, len(tasks))}/{len(tasks)} {t:.0f}s {positions/t:.0f} positions/s, '
                  f'{short} games cut short', flush=True)
            if short > max(20, .01*(lo+512-first)):
                raise SystemExit(f'{name}: {short} of {lo+512-first} games cut short; stopping')
            if shutil.disk_usage(OUT).free < H.RESERVE*2**30 and lo+512 < len(tasks):
                raise SystemExit(f'{name}: paused at {lo+512} games, under {H.RESERVE:g} GiB free (rerun to resume)')
    for a in arr.values():
        a.flush()
    np.save(OUT/f'{name}_pt_index.npy', np.asarray(index))
    np.save(done, np.asarray(index))
    progress.unlink(missing_ok=True)
    print(f'{name} done {len(games)} games {time.perf_counter()-started:.0f}s, {short} games cut short', flush=True)


def views(sets):
    """One directory of links per arm; the arm's extra block takes the board-mean slot ({set}_trunk.npy)."""
    for arm in ('pt', 'ex', *PROFILES):
        d = OUT.with_name(f'{OUT.name}_{arm}')
        d.mkdir(parents=True, exist_ok=True)
        for s in sets:
            links = {f'{s}_{k}.npy': f'{s}_{k}.npy' for k in ('scalars', 'pt_trunk', 'index', 'pt_index')}
            if arm != 'pt':
                links[f'{s}_trunk.npy'] = f'{s}_{arm}_trunk.npy'
            for link, target in links.items():
                if not (OUT/target).exists():
                    raise FileNotFoundError(OUT/target)
                if not (d/link).exists():
                    (d/link).symlink_to((OUT/target).resolve())
        print('view', d, flush=True)


def combined(sets):
    """semove_hslx_all: every extra block as an x_<name> block, for '+'-joined arms such as "pt+ex+w10"."""
    d = OUT.with_name(f'{OUT.name}_all')
    d.mkdir(parents=True, exist_ok=True)
    for s in sets:
        links = {f'{s}_{k}.npy': f'{s}_{k}.npy' for k in ('scalars', 'pt_trunk', 'index', 'pt_index')}
        links[f'{s}_x_index.npy'] = f'{s}_index.npy'
        links.update({f'{s}_x_{b}.npy': f'{s}_{b}_trunk.npy' for b in ('ex', *PROFILES)})
        for link, target in links.items():
            if not (OUT/target).exists():
                raise FileNotFoundError(OUT/target)
            if not (d/link).exists():
                (d/link).symlink_to((OUT/target).resolve())
    print('view', d, flush=True)


def check(name, rows=256):
    """The shared blocks must equal both_hsl's own rows of the same set (semove_hslf), and the extra blocks must
    differ from the played cell."""
    ref = Path('experiments/stylometry/results/both2/semove_hslf')
    a = {k: np.load(OUT/f'{name}_{k}.npy', mmap_mode='r')[:rows].astype(np.float32) for k in ('scalars', *BLOCKS)}
    for k in ('scalars', 'pt_trunk'):
        b = np.load(ref/f'{name}_{k}.npy', mmap_mode='r')[:rows].astype(np.float32)
        print(f'{name} {k}: max abs difference to semove_hslf {np.nanmax(np.abs(a[k]-b)):.4f} '
              f'(scale {np.nanmean(np.abs(b)):.3f})', flush=True)
    cell = a['pt_trunk'].reshape(-1, H.C)
    keep = np.linalg.norm(cell, axis=1) > 0
    for k in BLOCKS[1:]:
        v = a[k].reshape(-1, H.C)[keep]
        c = cell[keep]
        cos = (v*c).sum(1)/(np.linalg.norm(v, axis=1)*np.linalg.norm(c, axis=1)+1e-8)
        print(f'{name} {k}: cosine to the played cell mean {cos.mean():.3f}, 10% / 90% quantile '
              f'{np.quantile(cos, .1):.3f} / {np.quantile(cos, .9):.3f}; norm {np.linalg.norm(v, axis=1).mean():.2f} '
              f'(cell {np.linalg.norm(c, axis=1).mean():.2f})', flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--sets', nargs='+', default=[])
    parser.add_argument('--views', action='store_true')
    parser.add_argument('--check', nargs='*', default=[])
    parser.add_argument('--combined', nargs='*', default=[], help='sets to link into the _all view')
    args = parser.parse_args()
    if args.combined:
        combined(args.combined)
    if args.sets:
        with ProcessPoolExecutor(H.WORKERS, mp_context=multiprocessing.get_context('spawn')) as pool:
            device = torch.device('cuda')
            model = H.load_model(device)
            if os.environ.get('HSL_BLOCKS'):   # blocks fine-tuned by both_hslft replace the released ones
                tuned = torch.load(os.environ['HSL_BLOCKS'], map_location='cpu', weights_only=False)
                for i, state in tuned['hsl_blocks'].items():
                    model.blocks[i].load_state_dict(state)
                print(f"blocks {sorted(tuned['hsl_blocks'])} from {os.environ['HSL_BLOCKS']} "
                      f"(step {tuned.get('step')})", flush=True)
            metas ={'main': meta_rows(9), **{name: meta_rows(rank) for name, rank in PROFILES.items()}}
            if not np.array_equal(metas['main'], H.meta_rows()):
                raise ValueError('the main profile differs from both_hsl.profile()')
            if os.environ.get('HSL_COMPILE', '1') == '1':
                model = H.compiled(model)
            for name in args.sets:
                extract(name, pool, model, metas, device)
        if args.views:
            views(args.sets)
    for name in args.check:
        check(name)


if __name__ == '__main__':
    main()
