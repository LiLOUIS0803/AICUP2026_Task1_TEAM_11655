"""Fine-tune a both-color TokenEncoder with per-move SE-infinity features added to each own-move input.

The SE projection is zero-initialised, so step 0 equals the source checkpoint. Training uses the players
of the semove `train` set (16 games each); checkpoints are chosen on local validation only.
`--no-se` runs the same fine-tune without SE inputs (control for the effect of fine-tuning itself).
python -m experiments.stylometry.both_setrain --init both64_opp_long/best.pt --name se64 [--no-se]
"""
import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .big_train import TokenEncoder
from .both_semove import OUT as SEM
from .both_simulate import exp_score, methods, scores
from .both_train import _decisions, load
from .model import GE2ELoss
from .pipeline import atomic_checkpoint
from .scale_data import read

SE_DIM = 5+256
LEGACY_MODES = {'mean': ['mean'], 'point': ['pt'], 'both': ['mean', 'pt']}


def blocks_of(mode):
    """arm['se_input'] -> file stems of its 256-d blocks, in layout order. Modes: mean (board-mean trunk),
    point (move cell), both, or a '+'-joined list such as 'mean+pt+opp+mid6' (extra blocks: both_semove --extra)."""
    names = LEGACY_MODES.get(mode) or mode.split('+')
    return [{'mean': 'trunk', 'pt': 'pt_trunk'}.get(b, f'x_{b}') for b in names]


def se_dim(mode, block=256):
    """block: width of one feature block (256 for the SE trunk; arm key `se_block`, e.g. 384 for HumanSL)."""
    return 5+block*len(blocks_of(mode))


class SEEncoder(nn.Module):
    def __init__(self, arm, players, max_decisions, use_se=True):
        super().__init__()
        self.base = TokenEncoder(arm, players, max_decisions)
        width = arm['width']
        self.use_se = use_se
        # arm key se_dim: total width when the blocks differ (e.g. 384-d cell + 128-d compressed profile block)
        dim = int(arm['se_dim']) if 'se_dim' in arm else se_dim(arm.get('se_input', 'mean'), int(arm.get('se_block', 256)))
        self.se_norm = nn.LayerNorm(dim)
        self.se_proj = nn.Linear(dim, width)
        nn.init.zeros_(self.se_proj.weight); nn.init.zeros_(self.se_proj.bias)
        # skip_open: the first n own moves are never read (training and inference), so the embedding cannot lean
        # on the colour-specific opening repertoire. Games with no later move keep their opening.
        self.skip_open = int(arm.get('skip_open', 0))

    def forward(self, tokens, se):
        b = self.base
        t = tokens[:, :, b.own].long()
        mask = t[:, 0] >= 0
        if self.skip_open:
            later = mask & (b.own >= self.skip_open)[None]
            mask = torch.where(later.any(1, keepdim=True), later, mask)
        action = torch.where(mask, t[:, 0], 362)
        phase = torch.stack([t[:, 1]/400, b.own.expand_as(action)/200, t[:, 2]/361], -1).float()
        x = b.action(action)+b.position(b.own)+b.phase(phase*mask[..., None])
        if b.color is not None:
            x = x+b.color(tokens[:, 4, 0].long().clamp(0, 1))[:, None]
        if b.previous is not None:
            x = x+b.previous(torch.where(t[:, 3] >= 0, t[:, 3], 362))
        if self.use_se:
            s = torch.nan_to_num(se[:, :x.shape[1]].float())
            x = x+self.se_proj(self.se_norm(s))*mask[..., None]
        h = b.sequence(x, src_key_padding_mask=~mask)
        pooled = []
        edges = b.bins+[10**9]
        for lo, hi in zip(edges, edges[1:]):
            keep = mask & (b.own >= lo) & (b.own < hi)
            pooled.append((h*keep[..., None]).sum(1)/keep.sum(1, keepdim=True).clamp_min(1))
        return F.normalize(b.output(torch.cat(pooled, -1)), dim=-1, eps=1e-8)


SE_DIR = __import__('os').environ.get('SEMOVE_DIR', '')   # stored in checkpoints: where their features live


def _spec(late):
    """A feature spec is (uses moves 64-127, se_input mode, feature directory); a bare bool means the board-mean
    features, an empty directory means SEM (the released-trunk features unless SEMOVE_DIR is set)."""
    spec = late if isinstance(late, tuple) else (bool(late), 'mean')
    return (*spec, '')[:3]


def _files(name, late, mode, root=SEM):
    """File stems per half: scalars first, then the 256-d blocks in layout order [mean | move-cell]."""
    blocks = blocks_of(mode)
    halves = [[f'{name}_scalars']+[f'{name}_{b}' for b in blocks]]
    if late:
        halves.append([f'{name}_late_scalars']+[f'{name}_late_{b}' for b in blocks])
    base = np.load(root/f'{name}_index.npy')
    kinds = {'pt' if b == 'pt_trunk' else 'x' for b in blocks if b != 'trunk'}
    for kind in kinds:
        for stem in [f'{name}_{kind}']+([f'{name}_late_{kind}'] if late else []):
            if not np.array_equal(np.load(root/f'{stem}_index.npy'), base):
                raise ValueError(f'{stem}: extra features are not aligned with the base set')
    return halves


def _load_halves(name, late, mode, mmap, root=SEM):
    return [[np.load(root/f'{stem}.npy', mmap_mode=mmap) for stem in half] for half in _files(name, late, mode, root)]


def _fill(out, where, halves, local):
    """out[where, 64*h:64*(h+1)] = [scalars | blocks...] of rows `local` for each half h."""
    for h, arrays in enumerate(halves):
        lo = 0
        for a in arrays:
            width = a.shape[2]
            out[where, 64*h:64*(h+1), lo:lo+width] = torch.from_numpy(np.ascontiguousarray(a[local]))
            lo += width


def load_se(name, device, late=False):
    """All rows of one set as [n, K, dim] float16 on the device; `late` may be a spec from uses_late()."""
    late, mode, root = _spec(late)
    halves = _load_halves(name, late, mode, 'r', type(SEM)(root) if root else SEM)
    n = len(halves[0][0])
    out = torch.empty((n, 64*len(halves), sum(a.shape[2] for a in halves[0])), dtype=torch.float16)
    for lo in range(0, n, 4096):
        rows = np.arange(lo, min(lo+4096, n))
        _fill(out, torch.as_tensor(rows), halves, rows)
    return out.to(device)


def uses_late(checkpoint_state):
    """Feature spec of a checkpoint: (uses moves 64-127, se_input mode, feature directory). Pass it to load_se."""
    arm = checkpoint_state['arm']
    return (arm['decisions'] > 64, arm.get('se_input', 'mean'), checkpoint_state.get('se_dir', ''))


class SEStore:
    """Per-move SE rows of several sets; store[rows] returns [n, K, dim] on the device.

    Each set (and each half / feature block) stays a separate array, so no concatenated copy is made; rows
    are global indices over the sets in order. With SE_MMAP=1 the arrays are memory-mapped instead of read
    into RAM (needed when the full training set with both feature blocks exceeds host memory).
    """
    def __init__(self, names, device, late=False, mode='mean'):
        mmap = 'r' if __import__('os').environ.get('SE_MMAP') == '1' else None
        self.parts = [_load_halves(n, late, mode, mmap) for n in names]
        self.offsets = np.cumsum([0]+[len(p[0][0]) for p in self.parts])
        self.late, self.device, self.mode = late, device, mode

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, rows):
        rows = np.asarray(rows.cpu() if torch.is_tensor(rows) else rows, dtype=np.int64)
        width = sum(a.shape[2] for a in self.parts[0][0])
        out = torch.empty((len(rows), 128 if self.late else 64, width), dtype=torch.float16)
        seg = np.searchsorted(self.offsets, rows, side='right')-1
        for i, halves in enumerate(self.parts):
            where = np.flatnonzero(seg == i)
            if len(where):
                _fill(out, torch.as_tensor(where), halves, rows[where]-self.offsets[i])
        return out.to(self.device, non_blocking=True)


def symmetry_table(device):
    """[8, 363] action index maps for the board's dihedral symmetries (index = row * 19 + col from the top;
    361 pass and 362 padding are fixed points). Row 0 is the identity."""
    r, c = np.divmod(np.arange(361), 19)
    maps = [(r, c), (r, 18-c), (18-r, c), (18-r, 18-c), (c, r), (c, 18-r), (18-c, r), (18-c, 18-r)]
    table = np.stack([np.concatenate([a*19+b, [361, 362]]) for a, b in maps])
    return torch.as_tensor(table, device=device)


def apply_symmetry(tokens, sym, table):
    """Remap the action (row 0) and previous-opponent-action (row 3) of each game by its symmetry id."""
    out = tokens.clone()
    for row in (0, 3):
        a = tokens[:, row].long()
        mapped = table[sym][:, None].expand(-1, a.shape[1], -1).gather(2, a.clamp(min=0)[..., None])[..., 0]
        out[:, row] = torch.where(a >= 0, mapped, a).to(tokens.dtype)
    return out


def cross_colour_loss(e, objective):
    """GE2E across colours. e [players, games, d] with each player's first half of games played as Black and the
    second half as White: every game must pick its own player among the centroids of the other colour."""
    p, m, d = e.shape
    h = m//2
    scale = F.softplus(objective.raw_scale)+1e-6
    black, white = F.normalize(e[:, :h].mean(1), dim=-1), F.normalize(e[:, h:].mean(1), dim=-1)
    target = torch.arange(p, device=e.device).repeat_interleave(h)
    return .5*(F.cross_entropy(scale*e[:, :h].reshape(-1, d)@white.T, target)
               + F.cross_entropy(scale*e[:, h:].reshape(-1, d)@black.T, target))


def player_groups(indices, config):
    """Group token indices (sorted) by their training player, from the plan's game order."""
    plan = read(Path(config['output_dir'])/'plan.json')
    owner = np.repeat(np.arange(len(plan['train'])), [len(p['games']) for p in plan['train']])
    order = np.argsort(indices, kind='stable')
    who = owner[indices[order]]
    cuts = np.flatnonzero(np.diff(who))+1
    return [indices[order][g] for g in np.split(np.arange(len(order)), cuts)]


@torch.no_grad()
def embed_se(model, tokens, se, batch=1024):
    model.eval()
    out = []
    for lo in range(0, len(tokens), batch):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(model(tokens[lo:lo+batch], se[lo:lo+batch]).float().cpu())
    return torch.cat(out).numpy()


def pool_score(model, tokens, se_rows, se_all, pool, tok_np, method='knn1+centroid+hd0.25'):
    used = np.unique(np.concatenate([np.ravel(pool['candidates']), *pool['questions']]))
    v = np.zeros((len(tok_np), 128), np.float32)
    v[used] = embed_se(model, tokens[torch.as_tensor(used, device=tokens.device)], se_all[se_rows[used]])
    per = [scores(v, tok_np, pool)]
    return exp_score(methods(per, per[0]['hd'])[method], pool)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--init', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--no-se', action='store_true')
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--freeze', action='store_true', help='train only the SE input, output head and classifier')
    parser.add_argument('--train-sets', nargs='+', default=['train'])
    parser.add_argument('--scratch', action='store_true', help='random init (architecture from --init), no weights')
    parser.add_argument('--warmup', type=int, default=300)
    parser.add_argument('--arm-json', default='{}', help='scratch only: JSON overrides of the architecture/batch')
    parser.add_argument('--player-frac', type=float, default=1., help='scaling study: train on this share of players')
    parser.add_argument('--game-frac', type=float, default=1., help="scaling study: keep this share of each player's games")
    parser.add_argument('--more', action='store_true',
                        help='also train on the `more` set (both_more: held-out final players, excluded pilot '
                             'players, original candidates); the final pool is then no longer a new-player test')
    parser.add_argument('--more-val', action='store_true',
                        help='also train on `more_val` (the validation players): no new-player validation is left, '
                             'so best.pt holds the last evaluation instead of the best one')
    parser.add_argument('--hard', type=float, default=0., help='share of batch players drawn as hard-negative groups')
    parser.add_argument('--hard-k', type=int, default=3, help='nearest players added per hard anchor')
    parser.add_argument('--hard-start', type=int, default=1000, help='first step that uses hard negatives')
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read('experiments/stylometry/both2.json')
    tokens, _, pools, _, _ = load(config, device)
    tok_np = tokens.cpu().numpy()
    # one SE row per token index that has features
    tr_idx = np.concatenate([np.load(SEM/f'{t}_index.npy') for t in args.train_sets])
    lo_idx = np.load(SEM/'local_index.npy')
    overrides = __import__('json').loads(args.arm_json)
    late = args.scratch and overrides.get('decisions', 64) > 64
    # --init may also be a both_setrain checkpoint (keys base.*): continue it on its own feature spec
    head = torch.load(args.init, map_location='cpu', weights_only=False)
    resumed = not args.scratch and any(k.startswith('base.') for k in head['model'])
    if resumed:
        late, overrides = head['arm']['decisions'] > 64, {'se_input': head['arm'].get('se_input', 'mean')}
    del head
    more_groups = []
    extra = (['more'] if args.more else [])+(['more_val'] if args.more_val else [])
    for name in extra:
        from .both_more import load_more
        more_tok, grp = load_more(config, name)
        more_groups += [len(tokens)+g for g in grp]
        tokens = torch.cat([tokens, torch.as_tensor(more_tok, device=device, dtype=tokens.dtype)])
    se_all = SEStore([*args.train_sets, 'local', *extra], device, late, overrides.get('se_input', 'mean'))
    se_rows = np.full(len(tokens), -1, np.int64)
    se_rows[tr_idx] = np.arange(len(tr_idx)); se_rows[lo_idx] = len(tr_idx)+np.arange(len(lo_idx))
    se_rows[len(tok_np):] = len(tr_idx)+len(lo_idx)+np.arange(len(tokens)-len(tok_np))
    assert len(se_all) == len(tr_idx)+len(lo_idx)+len(tokens)-len(tok_np)
    state = torch.load(args.init, map_location='cpu', weights_only=False)
    arm = dict(state['arm'])
    if args.arm_json != '{}':
        if not args.scratch:
            raise ValueError('--arm-json changes the architecture; use it with --scratch')
        arm.update(__import__('json').loads(args.arm_json))
    groups = [g for g in player_groups(tr_idx, config) if len(g) >= arm['games_per_player']]
    if args.player_frac < 1 or args.game_frac < 1:
        sub = np.random.default_rng(12345)
        keep = np.sort(sub.permutation(len(groups))[:int(round(len(groups)*args.player_frac))])
        groups = [groups[i] for i in keep]
        if args.game_frac < 1:
            groups = [np.sort(sub.permutation(g)[:max(arm['games_per_player'], int(round(len(g)*args.game_frac)))])
                      for g in groups]
    groups += [g for g in more_groups if len(g) >= arm['games_per_player']]
    print(f'{args.name}: {len(groups)} training players, {sum(map(len, groups))} games', flush=True)
    # sym_ids: every (player, board symmetry) pair is a training identity; evaluation uses the identity map.
    sym_ids = bool(arm.get('sym_ids'))
    n_classes = len(groups)*(8 if sym_ids else 1)
    table = symmetry_table(device)
    table_size = (state['model']['base.position.weight'].shape[0] if 'base.position.weight' in state['model']
                  else _decisions(state))
    model = SEEncoder(arm, n_classes, max(table_size, arm['decisions']), not args.no_se).to(device)
    objective = GE2ELoss().to(device)
    if args.scratch:
        nn.init.normal_(model.se_proj.weight, std=0.02)
        with torch.no_grad():
            objective.raw_scale.fill_(10)
    elif resumed:
        if state['model']['base.classifier'].shape[0] != n_classes:
            raise ValueError('The checkpoint was trained on a different set of players')
        model.load_state_dict(state['model'])
        with torch.no_grad():
            objective.raw_scale.fill_(10)   # the loss scale is not stored; both_seft restarts it the same way
    else:
        weights = {k: v for k, v in state['model'].items() if k != 'classifier'}
        missing = model.base.load_state_dict(weights, strict=False)
        assert missing.missing_keys == ['classifier'], missing
        objective.load_state_dict(state['objective'])
    if args.freeze:
        for n, q in model.named_parameters():
            q.requires_grad = n.startswith(('se_', 'base.output', 'base.classifier'))
    params = [q for q in model.parameters() if q.requires_grad]+list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warm = args.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s+1)/warm)*0.5*(1+math.cos(math.pi*min(s, args.steps)/args.steps)))
    out = Path(config['output_dir'])/'arms'/args.name; out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed); torch.manual_seed(args.seed)
    val = pools['validation']
    best = pool_score(model, tokens, se_rows, se_all, val, tok_np)
    print(f'{args.name} step=0 validation={best:.4f}', flush=True)
    atomic_checkpoint(out/'best.pt', {'arm': arm, 'use_se': not args.no_se, 'players': n_classes,
                                      'model': model.state_dict(), 'step': 0, 'validation': best, 'init': args.init,
                                      'scratch': args.scratch, 'train_sets': args.train_sets, 'more': args.more,
                                      'more_val': args.more_val, 'se_dir': SE_DIR})
    p, m = arm['players_per_batch'], arm['games_per_player']
    # cross_colour: 1 = cross-colour GE2E only, 2 = standard GE2E + cross-colour GE2E. Batches then hold m/2 Black
    # and m/2 White games per player, drawn from players that have enough of both.
    cross = int(arm.get('cross_colour', 0))
    open_drop, open_max = float(arm.get('open_drop', 0)), int(arm.get('open_max', 32))
    if cross:
        col = tokens[:, 4, 0].cpu().numpy()
        halves = [(g[col[g] == 0], g[col[g] == 1]) for g in groups]
        eligible = [j for j, (b, w) in enumerate(halves) if len(b) >= m//2 and len(w) >= m//2]
        print(f'{args.name}: cross-colour batches from {len(eligible)} of {len(groups)} players', flush=True)
    # diverse_open q: for a share q of the players in a batch, the m games are drawn from one colour with pairwise
    # different openings (first 4 own moves), so GE2E positives cannot rest on a repeated opening.
    diverse = float(arm.get('diverse_open', 0))
    if diverse:
        tok_cpu = tokens[:, [0, 4]].cpu().numpy()
        key = [(int(c), tuple(a[:4])) for a, c in zip(tok_cpu[:, 0], tok_cpu[:, 1, 0])]
        options = []
        for g in groups:
            by_colour = {}
            for i in g:
                by_colour.setdefault(key[i][0], {}).setdefault(key[i][1], []).append(int(i))
            options.append([list(d.values()) for d in by_colour.values() if len(d) >= m])
        print(f'{args.name}: diverse-opening batches possible for {sum(map(bool, options))} of {len(groups)} players',
              flush=True)

        def draw(j):
            if options[j] and rng.random() < diverse:
                keys = rng.choice(options[j])
                return [rng.choice(k) for k in rng.sample(keys, m)]
            return [int(i) for i in rng.sample(list(groups[j]), m)]
    started = time.perf_counter()
    for step in range(1, args.steps+1):
        model.train(); opt.zero_grad(set_to_none=True)
        if args.hard and step >= args.hard_start:
            if (step-args.hard_start) % 500 == 0:
                # nearest training players by classifier prototype (cosine), refreshed every 500 steps
                with torch.no_grad():
                    w = F.normalize(model.base.classifier.float(), dim=-1)
                    sim = w@w.T
                    sim.fill_diagonal_(-2)
                    neighbours = sim.topk(args.hard_k, dim=1).indices.cpu().numpy()
            chosen, seen = [], set()
            n_hard = int(p*args.hard)
            while len(chosen) < n_hard:
                a = rng.randrange(len(groups))
                for j in [a, *neighbours[a]]:
                    if j not in seen and len(chosen) < n_hard:
                        seen.add(int(j)); chosen.append(int(j))
            while len(chosen) < p:
                j = rng.randrange(len(groups))
                if j not in seen:
                    seen.add(j); chosen.append(j)
        else:
            chosen = rng.sample(eligible, p) if cross else rng.sample(range(len(groups)), p)
        if cross:
            idx = np.asarray([int(i) for j in chosen for part in halves[j] for i in rng.sample(list(part), m//2)])
        elif diverse:
            idx = np.asarray([i for j in chosen for i in draw(j)])
        else:
            idx = np.asarray([int(i) for j in chosen for i in rng.sample(list(groups[j]), m)])
        it = torch.as_tensor(idx, device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            batch_tokens = tokens[it]
            if open_drop:
                # opening dropout: hide the first n own moves of some games, keeping at least 8 moves
                length = (batch_tokens[:, 0] >= 0).sum(1)
                n = torch.randint(1, open_max+1, (len(it),), device=device)
                n = torch.where(torch.rand(len(it), device=device) < open_drop, n, torch.zeros_like(n))
                n = torch.minimum(n, (length-8).clamp(min=0))
                cut = torch.arange(batch_tokens.shape[2], device=device)[None] < n[:, None]
                batch_tokens = batch_tokens.clone()
                batch_tokens[:, :4] = torch.where(cut[:, None], torch.full_like(batch_tokens[:, :4], -1), batch_tokens[:, :4])
            if sym_ids:
                sym = torch.as_tensor([rng.randrange(8) for _ in chosen], device=device).repeat_interleave(m)
                batch_tokens = apply_symmetry(batch_tokens, sym, table)
            e = F.normalize(model(batch_tokens, se_all[se_rows[idx]]).float(), dim=-1)
            metric = objective(e.reshape(p, m, -1)) if cross != 1 else 0.
            if cross:
                metric = metric+cross_colour_loss(e.reshape(p, m, -1), objective)
            target = torch.as_tensor(chosen, device=device).repeat_interleave(m)
            if sym_ids:
                target = target*8+sym
            cosine = e@F.normalize(model.base.classifier, dim=-1).T
            if arm.get('margin'):  # additive cosine margin on the true class (CosFace)
                cosine = cosine-arm['margin']*F.one_hot(target, cosine.shape[1]).to(cosine.dtype)
            ce = F.cross_entropy(arm['classifier_scale']*cosine, target)
            loss = metric+arm['ce_weight']*ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5)
        opt.step(); sched.step()
        if step % 500 == 0:
            print(f'{args.name} step={step} ge2e={metric.item():.3f} ce={ce.item():.3f} '
                  f'{(time.perf_counter()-started)/step:.3f}s/step', flush=True)
        if step % 1000 == 0 or step == args.steps:
            score = pool_score(model, tokens, se_rows, se_all, val, tok_np)
            if score > best or args.more_val:
                best = score
                atomic_checkpoint(out/'best.pt', {'arm': arm, 'use_se': not args.no_se, 'players': n_classes,
                                                  'model': model.state_dict(), 'step': step, 'validation': score,
                                                  'init': args.init, 'scratch': args.scratch,
                                                  'train_sets': args.train_sets, 'more': args.more,
                                                  'more_val': args.more_val, 'se_dir': SE_DIR})
            print(f'{args.name} step={step} validation={score:.4f} best={best:.4f}', flush=True)
    if (out/'best.pt').exists():
        ck = torch.load(out/'best.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
    final = pool_score(model, tokens, se_rows, se_all, pools['final'], tok_np)
    print(f'{args.name} final={final:.4f} (best validation {best:.4f})', flush=True)


if __name__ == '__main__':
    main()
