"""KataGo HumanSL (b18c384nbt-humanv0, PyTorch checkpoint) trunk features at a player's own moves: a second
feature source next to the SE network. Needs tools/KataGo/python (sparse checkout of lightvector/KataGo v1.15.3) and
tools/humansl/b18c384nbt-humanv0.ckpt.

Per own move: the position BEFORE the move is encoded with KataGo's own featurizer (features.py), the network runs
with one fixed HumanSL profile (Fox, rated, 1d vs 1d, byo-yomi), and we read the final trunk activation
[384, 19, 19] at the played point and its board mean, plus 5 scalars (log p and log(1 + rank) of the played move,
policy entropy, predicted lead / 20, win - loss probability).

--sets ...: features in the both_semove layout under results/both2/semove_hsl (HSL_DIR), so both_setrain reads them
with SEMOVE_DIR=<that directory> and arm key "se_block": 384. Per set: {set}_scalars.npy [G, 64, 5],
{set}_pt_trunk.npy [G, 64, 384] (played cell; zeros for a pass), with --mean also {set}_trunk.npy [G, 64, 384]
(board mean; alone it is far weaker than the cell block and adds little to it), {set}_index.npy and
{set}_pt_index.npy (row order copied from the released-trunk SE set). --late writes own moves 64-127 as
{set}_late_*. float16, resumable.
--bench N: speed and sanity check on N official games.
python -m experiments.stylometry.both_hsl --sets local official train train2 --mean
python -m experiments.stylometry.both_hsl --sets questions all more more_val [--late]
python -m experiments.stylometry.both_hsl --bench 40
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.strength.go import parse_sgf

KATA = Path('tools/KataGo/python')
CKPT = Path('tools/humansl/b18c384nbt-humanv0.ckpt')
REL = Path('experiments/stylometry/results/both2/semove')          # row order of every set
OUT = Path(os.environ.get('HSL_DIR', 'experiments/stylometry/results/both2/semove_hsl'))
N = 19
K = 64
C = 384
COLS = 'ABCDEFGHJKLMNOPQRST'
WORKERS = int(os.environ.get('SEMOVE_WORKERS', 13))
BATCH = int(os.environ.get('SEMOVE_BATCH', 1024))
RESERVE = float(os.environ.get('HSL_RESERVE_GB', 3))                # pause when the disk has less than this free
SLICE = 512                                                         # rows per forward pass (one compiled shape)
# float16 matches float32 to cosine 1.00000 (bfloat16: 0.99998); the pilot directory semove_hsl was written with bfloat16
AMP = torch.bfloat16 if os.environ.get('HSL_AMP') == 'bf16' else torch.float16
sys.path.insert(0, str(KATA))


def load_model(device):
    from load_model import load_model_state_dict
    from model_pytorch import Model
    state = torch.load(CKPT, map_location='cpu', weights_only=False)
    model = Model(state['config'], N)
    model.initialize()
    model.load_state_dict(load_model_state_dict(state))
    return model.to(device).eval()


def compiled(model):
    """channels_last + torch.compile: 1,700 -> 5,100 positions/s on the 4090 with the same outputs."""
    return torch.compile(model.to(memory_format=torch.channels_last))


def profile():
    from sgfmetadata import SGFMetadata
    return SGFMetadata(inverseBRank=9, inverseWRank=9, bIsHuman=True, wIsHuman=True, gameIsUnrated=False,
                       gameRatednessIsUnknown=False, tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=300,
                       periodTimeSeconds=10, byoYomiPeriods=5, gameDate=datetime.date(2020, 6, 1),
                       source=SGFMetadata.SOURCE_FOX)


def meta_rows():
    """HumanSL metadata row for Black to move and for White to move: [2, 192]."""
    from board import Board
    p = profile()
    return np.stack([p.get_metadata_row(nextPlayer=pla, boardArea=N*N) for pla in (Board.BLACK, Board.WHITE)]
                    ).astype(np.float32)


def fast_board():
    """KataGo's Python board reads numpy arrays one element at a time and its ladder search builds three 722-item
    work lists per call. Plain lists and cheap work lists give identical input planes (checked on 3,832 positions)
    in less than half the time."""
    import inspect
    import textwrap
    import board as module
    Board = module.Board
    if getattr(Board, 'fast', False):
        return
    arrays = ('board', 'group_head', 'group_stone_count', 'group_liberty_count', 'group_next', 'group_prev')
    init = Board.__init__

    def __init__(self, size, copy_other=None):
        if copy_other is None:
            init(self, size)
            for name in arrays:
                setattr(self, name, getattr(self, name).tolist())
            return
        d = self.__dict__
        d.update(copy_other.__dict__)
        for name in arrays:
            d[name] = d[name][:]
        d['num_captures_made'] = dict(d['num_captures_made'])
        d['num_non_pass_moves_made'] = dict(d['num_non_pass_moves_made'])

    source = textwrap.dedent(inspect.getsource(Board.searchIsLadderCaptured))
    for old, new in (('[[] for i in range(arrSize)]', '[None]*arrSize'), ('[0 for i in range(arrSize)]', '[0]*arrSize'),
                     ('[None for i in range(arrSize)]', '[None]*arrSize')):  # every level assigns before it reads
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    scope = {}
    exec(source, vars(module), scope)
    Board.__init__, Board.searchIsLadderCaptured, Board.fast = __init__, scope['searchIsLadderCaptured'], True
    if os.environ.get('HSL_FAST_AREA', '1') == '1':
        Board.calculateArea = fast_area(Board)


def fast_area(Board):
    """Replacement for Board.calculateArea with every flag set (area scoring, as the Chinese rules ask): the same
    result as KataGo's recursive pass-alive (Benson) code, from one flood fill per player.
    Per player: regions = connected sets of points that are not the player's stones. A region is vital for a group
    when every empty point of it touches the group; groups with fewer than two vital regions among the regions that
    touch only surviving groups are removed, until nothing changes. Marked for the player: surviving (pass-alive)
    groups, regions without opposing stones, and regions with at most one point away from the player's stones that
    touch only surviving groups. Stones not marked by either player keep their own colour."""
    slow, points = Board.calculateArea, {}
    EMPTY, WALL = Board.EMPTY, Board.WALL

    def calculateArea(self, result, nonPassAliveStones, safeBigTerritories, unsafeBigTerritories, suicide):
        if not (nonPassAliveStones and safeBigTerritories and unsafeBigTerritories):
            return slow(self, result, nonPassAliveStones, safeBigTerritories, unsafeBigTerritories, suicide)
        board, heads, adj, size = self.board, self.group_head, self.adj, self.size
        on_board = points.get(size) or points.setdefault(size, [self.loc(x, y) for y in range(size) for x in range(size)])
        for i in range(self.arrsize):
            result[i] = EMPTY
        for pla in (Board.BLACK, Board.WHITE):
            if pla not in board:
                continue
            opp, region_of, regions, vital_count = Board.get_opp(pla), [-1]*self.arrsize, [], {}
            for start in on_board:
                if region_of[start] >= 0 or board[start] == pla:
                    continue
                index = region_of[start] = len(regions)
                region, has_opp, inner, vital, i = [start], False, 0, None, 0
                while i < len(region):
                    loc = region[i]; i += 1
                    here = board[loc]
                    if here == opp:
                        has_opp = True
                    # groups next to this point, wanted only while the region can still be vital for some group
                    near = None if vital is not None and not vital or not (suicide or here == EMPTY) else set()
                    touches = False
                    for d in adj:
                        v = board[loc+d]
                        if v == pla:
                            touches = True
                            if near is not None:
                                near.add(heads[loc+d])
                        elif v != WALL and region_of[loc+d] < 0:
                            region_of[loc+d] = index; region.append(loc+d)
                    inner += not touches
                    if near is not None:
                        vital = near if vital is None else vital & near
                regions.append((region, has_opp, inner, vital or ()))
                for head in vital or ():
                    vital_count[head] = vital_count.get(head, 0)+1
            safe = [False]*len(regions)            # touches only pass-alive groups
            if any(c >= 2 for c in vital_count.values()):   # otherwise the first round removes every group
                touching = {}                      # group -> regions next to it
                for loc in on_board:
                    if board[loc] == pla:
                        near = touching.setdefault(heads[loc], set())
                        for d in adj:
                            if region_of[loc+d] >= 0:
                                near.add(region_of[loc+d])
                alive, safe = set(touching), [True]*len(regions)
                while True:
                    count = dict.fromkeys(alive, 0)
                    for index, entry in enumerate(regions):
                        if safe[index]:
                            for head in entry[3]:
                                if head in count:
                                    count[head] += 1
                    removed = [head for head in alive if count[head] < 2]
                    if not removed:
                        break
                    for head in removed:
                        alive.discard(head)
                        for index in touching[head]:
                            safe[index] = False
                for loc in on_board:
                    if board[loc] == pla and heads[loc] in alive:
                        result[loc] = pla
            for index, (region, has_opp, inner, _) in enumerate(regions):
                if not has_opp or inner <= 1 and safe[index]:
                    for loc in region:
                        result[loc] = pla
        for loc in on_board:
            if result[loc] == EMPTY:
                result[loc] = board[loc]
    return calculateArea


def ladder_cache(features):
    """Ladder results per position (stones + ko point) within one game: of the three boards an own move asks about,
    the one two plies back was solved at the previous own move."""
    solve, seen = type(features).iterLadders, {}

    def cached(board, f):
        key = (board.zobrist, board.simple_ko_point)
        if key not in seen:
            found = []
            solve(features, board, lambda loc, pos, moves: found.append((loc, pos, moves)))
            seen[key] = found
        for hit in seen[key]:
            f(*hit)
    features.iterLadders = cached


def game_inputs(task, *, slots=None):
    """Inputs of one side's own moves 0..moves-1 (slot k = own move k, passes included): packed bin planes
    [k, ceil(22*361/8)] uint8, glob [k, 19] float32, played [k] (policy index, 361 = pass), and the number of own
    moves the record holds (up to `moves`). Fewer rows than that means the replay stopped at a move KataGo's
    board rejects; an unreadable game gives no rows. A fourth task item `first` starts at own move `first`
    (slot k = own move first + k; the count is then of own moves first..moves-1).
    Optional slots select zero-based own decisions within that interval, preserving all board history."""
    sgf, color, moves, *rest = task
    first = rest[0] if rest else 0
    from board import Board
    from features import Features
    from gamestate import GameState
    if not hasattr(game_inputs, 'features'):
        import modelconfigs
        fast_board()
        game_inputs.features = Features(modelconfigs.config_of_name['b18c384nbt-humanv0']
                                        if 'b18c384nbt-humanv0' in modelconfigs.config_of_name
                                        else modelconfigs.config_of_name['b18c384nbt'], N)
    features = game_inputs.features
    ladder_cache(features)
    empty = (np.zeros((0, (22*N*N+7)//8), np.uint8), np.zeros((0, 19), np.float32), np.zeros(0, np.int16), 0)
    try:
        g = parse_sgf(sgf)
    except ValueError:
        return empty
    if g.size != N:
        return empty
    side = lambda c: Board.BLACK if c == 'B' else Board.WHITE
    xy = lambda m: (COLS.index(m[0].upper()), N-int(m[1:]))
    gs = GameState(N, GameState.RULES_CHINESE)
    stop = min(moves, sum(c == color for c, _ in g.moves))
    expected = max(0, stop-first) if slots is None else sum(first <= i < stop for i in slots)
    bins, globs, played, own_i = [], [], [], 0
    # Only the record may be at fault (a setup stone or move KataGo's board rejects): the game then ends there and
    # what was read so far is kept. A failure inside the featurizer is ours and stops the run.
    try:
        if g.initial:
            for c, m in g.initial:
                gs.board.set_stone(side(c), gs.board.loc(*xy(m)))
            gs.boards = [gs.board.copy()]
    except Exception:
        return (*empty[:3], expected)
    for c, m in g.moves:
        pla = side(c)
        try:
            if m.lower() == 'pass':
                loc, idx = Board.PASS_LOC, N*N
            else:
                x, y = xy(m)
                loc, idx = gs.board.loc(x, y), y*N+x
        except Exception:
            break
        if c == color:
            if own_i >= first and (slots is None or own_i in slots):
                gs.board.pla = pla
                b, gl = gs.get_input_features(features)
                if not np.array_equal(b[0], b[0] != 0):
                    raise ValueError('non-binary input plane')
                bins.append(np.packbits(b[0].astype(bool).reshape(-1)))
                globs.append(gl[0].astype(np.float32)); played.append(idx)
            own_i += 1
            if own_i >= moves:
                break
        try:
            gs.play(pla, loc)
        except Exception:
            break
    if not bins:
        return (*empty[:3], expected)
    return np.stack(bins), np.stack(globs), np.asarray(played, np.int16), expected


def unpack(bins):
    return np.unpackbits(bins, axis=1, count=22*N*N).reshape(len(bins), 22, N, N)


@torch.no_grad()
def forward(model, bins, globs, metas, played, device, amp=True, pad=0):
    """cell [k, 384], mean [k, 384], scalars [k, 5] (log p, log1p(rank), entropy, lead / 20, win - loss), rank [k].
    bins: unpacked [k, 22, 19, 19] uint8. pad: repeat rows up to this batch size (a compiled model keeps one shape)."""
    from model_pytorch import ExtraOutputs
    k = len(played)
    if k < pad:
        rows = np.arange(pad) % k
        return tuple(a[:k] for a in forward(model, bins[rows], globs[rows], metas[rows], played[rows], device, amp))
    extra = ExtraOutputs(['trunkfinal'])
    with torch.autocast('cuda', dtype=AMP, enabled=amp):
        x = torch.as_tensor(bins, device=device).float().contiguous(memory_format=torch.channels_last)
        out = model(x, torch.as_tensor(globs, device=device),
                    input_meta=torch.as_tensor(metas, device=device), extra_outputs=extra)
    trunk = extra.returned['trunkfinal'].float()                       # [k, 384, 19, 19]
    head = out[0]                                                      # main head, raw outputs
    logp = torch.log_softmax(head[0][:, 0].float(), 1)                 # main policy [k, 362]
    idx = torch.as_tensor(np.asarray(played, np.int64), device=device)
    lp = logp.gather(1, idx[:, None])[:, 0]
    rank = (logp > lp[:, None]).sum(1)
    entropy = -(logp.exp()*logp).sum(1)
    value = torch.softmax(head[1].float(), 1)                          # win, loss, no result
    scalars = torch.stack([lp, torch.log1p(rank.float()), entropy, head[2].float()[:, 2], value[:, 0]-value[:, 1]], 1)
    flat = trunk.flatten(2)                                            # [k, 384, 361]
    cell = flat.gather(2, idx.clamp(max=N*N-1)[:, None, None].expand(-1, flat.shape[1], 1))[:, :, 0]
    cell = cell*(idx < N*N)[:, None]
    if amp and not (torch.isfinite(cell).all() and torch.isfinite(scalars).all()):   # half-precision overflow
        return forward(model, bins, globs, metas, played, device, False)
    return cell.cpu().numpy(), flat.mean(2).cpu().numpy(), scalars.cpu().numpy(), rank.cpu().numpy()


def set_games(name):
    """[(sgf, color)] of a set and the index array stored with it (the released-trunk SE set's, where one exists)."""
    if name in ('more', 'more_val'):
        from .both_more import CONFIG, games
        from .scale_data import read
        todo = games(read(CONFIG), name)
        if name == 'more_val':   # has no released-trunk copy: rows are those of more_val.npz
            return todo, np.arange(len(todo))
    idx = np.load(REL/f'{name}_index.npy')
    if name == 'more':
        pass
    elif name == 'official':
        from .both_se import official_games
        todo = official_games()
    elif name == 'questions':
        from .both_se import question_games
        todo = question_games()
    else:
        from .both_semove import plan_games
        todo = plan_games(idx)
    if len(todo) != len(idx):
        raise ValueError(f'{name}: {len(todo)} games for {len(idx)} index rows')
    return todo, idx


def extract(name, pool, model, metas, device, late=False, mean=False):
    """Own moves 0-63, or 64-127 with `late` (files {name}_late_*). Resumable: progress (games completed, a
    multiple of the 512-game chunk) is saved every 8 chunks."""
    source, skip = name, K if late else 0
    if late:
        name = f'{name}_late'
    done, progress = OUT/f'{name}_index.npy', OUT/f'{name}_progress.npy'
    has_mean = (OUT/f'{name}_trunk.npy').exists()
    if done.exists():
        if mean and not has_mean:
            raise SystemExit(f'{name}: already extracted without the board-mean block; remove the set to redo it')
        return
    if progress.exists() and has_mean != mean:   # one block would stay half-written under a finished index
        raise SystemExit(f"{name}: the partial extraction was started {'with' if has_mean else 'without'} --mean")
    OUT.mkdir(parents=True, exist_ok=True)
    games, index = set_games(source)
    widths = {'scalars': 5, **({'trunk': C} if mean else {}), 'pt_trunk': C}
    if progress.exists():
        arr = {k: np.load(OUT/f'{name}_{k}.npy', mmap_mode='r+') for k in widths}
        first = int(np.load(progress))
        if arr['scalars'].shape[:2] != (len(games), K):
            raise ValueError('Partial extraction has a different game list')
    else:
        arr = {k: np.lib.format.open_memmap(OUT/f'{name}_{k}.npy', 'w+', np.float16, (len(games), K, w))
               for k, w in widths.items()}
        arr['scalars'][:] = np.nan; first = 0
    started, buf, short, positions = time.perf_counter(), [], 0, 0

    def flush():
        if not buf:
            return
        bins = unpack(np.concatenate([b[1] for b in buf]))
        globs, played = np.concatenate([b[2] for b in buf]), np.concatenate([b[3] for b in buf])
        meta = metas[np.concatenate([np.full(len(b[3]), b[4]) for b in buf])]
        # fixed slices: one cudnn plan and a small, steady GPU footprint
        parts = [forward(model, bins[lo:lo+SLICE], globs[lo:lo+SLICE], meta[lo:lo+SLICE], played[lo:lo+SLICE],
                         device, pad=SLICE) for lo in range(0, len(played), SLICE)]
        out = dict(zip(('pt_trunk', 'trunk', 'scalars'), (np.concatenate([p[i] for p in parts]) for i in range(3))))
        o = 0
        for g, _, _, mv, _ in buf:
            k = len(mv)
            for kind, a in arr.items():
                a[g, :k] = out[kind][o:o+k]
            o += k
        buf.clear()

    tasks = [(s, c, skip+K, skip) for s, c in games]
    pending = pool.map(game_inputs, tasks[first:first+512], chunksize=8)
    for lo in range(first, len(tasks), 512):
        current = pending
        if lo+512 < len(tasks):
            pending = pool.map(game_inputs, tasks[lo+512:lo+1024], chunksize=8)
        for g, (bins, globs, played, expected) in enumerate(current, lo):
            short += len(played) < expected; positions += len(played)
            if len(played):
                buf.append((g, bins, globs, played, int(games[g][1] == 'W')))
            if sum(len(b[3]) for b in buf) >= BATCH:
                flush()
        flush()
        if (lo//512) % 8 == 0:
            for a in arr.values():
                a.flush()
            np.save(progress, lo+512)
            t = time.perf_counter()-started
            print(f'{name} {min(lo+512, len(tasks))}/{len(tasks)} {t:.0f}s {positions/t:.0f} positions/s, '
                  f'{short} games cut short', flush=True)
            if short > max(20, .01*(lo+512-first)):   # every full set so far had none: this many means a fault
                raise SystemExit(f'{name}: {short} of {lo+512-first} games cut short; stopping')
            if shutil.disk_usage(OUT).free < RESERVE*2**30 and lo+512 < len(tasks):   # the disk is shared
                raise SystemExit(f'{name}: paused at {lo+512} games, under {RESERVE:g} GiB free (rerun to resume)')
    for a in arr.values():
        a.flush()
    np.save(OUT/f'{name}_pt_index.npy', np.asarray(index))
    np.save(done, np.asarray(index))
    progress.unlink(missing_ok=True)
    print(f'{name} done {len(games)} games {time.perf_counter()-started:.0f}s, {short} games cut short', flush=True)


def bench(count, moves):
    from .both_se import official_games
    games = official_games()[:count]
    t = time.time()
    rows = [game_inputs((sgf, color, moves)) for sgf, color in games]
    k = sum(len(r[2]) for r in rows)
    print(f'featurizer: {len(games)} games, {k} positions, {(time.time()-t)/max(k, 1)*1000:.1f} ms per position on one core',
          flush=True)
    bins = unpack(np.concatenate([r[0] for r in rows]))
    globs, played = np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows])
    metas = meta_rows()[np.concatenate([np.full(len(r[2]), int(c == 'W')) for r, (_, c) in zip(rows, games)])]
    device = torch.device('cuda')
    model = load_model(device)
    for amp in (False, True):
        forward(model, bins[:64], globs[:64], metas[:64], played[:64], device, amp)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
        out = [forward(model, bins[lo:lo+256], globs[lo:lo+256], metas[lo:lo+256], played[lo:lo+256], device, amp)
               for lo in range(0, k, 256)]
        torch.cuda.synchronize()
        scal, rank = np.concatenate([o[2] for o in out]), np.concatenate([o[3] for o in out])
        cell = np.concatenate([o[0] for o in out])
        print(f'network (autocast {amp}): {k/(time.time()-t):.0f} positions/s, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB; '
              f'played move log p {scal[:, 0].mean():.3f}, top-1 {np.mean(rank == 0):.3f}, top-5 {np.mean(rank < 5):.3f}; '
              f'cell vector norm {np.linalg.norm(cell, axis=1).mean():.2f}; scalar means {np.round(scal.mean(0), 3)}', flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--bench', type=int, default=0)
    parser.add_argument('--moves', type=int, default=K)
    parser.add_argument('--sets', nargs='+', default=[])
    parser.add_argument('--late', action='store_true', help='own moves 64-127 ({set}_late_* files)')
    parser.add_argument('--mean', action='store_true', help='also store the board-mean block')
    args = parser.parse_args()
    if args.bench:
        bench(args.bench, args.moves)
    if args.sets:
        # Board-replay workers are spawned before CUDA is initialised in this process.
        with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context('spawn')) as pool:
            device = torch.device('cuda')
            model, metas = load_model(device), meta_rows()
            if os.environ.get('HSL_BLOCKS'):   # blocks fine-tuned by both_hslft replace the released ones
                tuned = torch.load(os.environ['HSL_BLOCKS'], map_location='cpu', weights_only=False)
                for i, state in tuned['hsl_blocks'].items():
                    model.blocks[i].load_state_dict(state)
                print(f"blocks {sorted(tuned['hsl_blocks'])} from {os.environ['HSL_BLOCKS']} "
                      f"(step {tuned.get('step')})", flush=True)
            if os.environ.get('HSL_COMPILE', '1') == '1':
                model = compiled(model)
            for name in args.sets:
                extract(name, pool, model, metas, device, args.late, args.mean)


if __name__ == '__main__':
    main()
