"""Full-scale GE2E training on black-decision tokens, with a rank head and rank-aware retrieval."""
import math
from pathlib import Path
import random
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from .big_data import held_out
from .model import GE2ELoss
from .pipeline import atomic_checkpoint
from .scale_data import RANKS, read, save, sha

LEGACY = [own for start in (0, 32, 64) for own in range(start, start+4)]


def decisions(arm):
    return LEGACY if arm['decisions'] == 'legacy' else list(range(arm['decisions']))


class TokenEncoder(nn.Module):
    """Observed black actions + own-move position + progress; bins pool by own-move index."""
    def __init__(self, arm, players, max_decisions):
        super().__init__()
        width, self.bins = arm['width'], arm['pool_bins']
        self.register_buffer('own', torch.as_tensor(decisions(arm)))
        self.action = nn.Embedding(363, width, padding_idx=362)
        self.previous = nn.Embedding(363, width) if arm.get('previous_white') else None
        self.position = nn.Embedding(max_decisions, width)
        self.phase = nn.Linear(3, width)
        # Optional: row 4, column 0 of both-color tokens marks the player's color (0 B, 1 W).
        self.color = nn.Embedding(2, width) if arm.get('color') else None
        layer = nn.TransformerEncoderLayer(width, arm['heads'], dim_feedforward=2*width,
                                           dropout=arm['dropout'], batch_first=True, norm_first=True)
        self.sequence = nn.TransformerEncoder(layer, arm['layers'], enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width*len(self.bins)), nn.Linear(width*len(self.bins), arm['embedding']))
        self.classifier = nn.Parameter(torch.randn(players, arm['embedding'])*0.02)
        self.rank = nn.Sequential(nn.Linear(arm['embedding'], 64), nn.GELU(), nn.Linear(64, len(RANKS)))

    def forward(self, tokens):
        # tokens: [B, 4, K] int16 rows = action, turn, occupancy, previous white action; -1 pads.
        t = tokens[:, :, self.own].long()
        mask = t[:, 0] >= 0
        if not mask.any(1).all():
            raise ValueError('An empty game cannot be embedded')
        action = torch.where(mask, t[:, 0], 362)
        phase = torch.stack([t[:, 1]/400, self.own.expand_as(action)/200, t[:, 2]/361], -1).float()
        x = self.action(action)+self.position(self.own)+self.phase(phase*mask[..., None])
        if self.color is not None:
            x = x+self.color(tokens[:, 4, 0].long().clamp(0, 1))[:, None]
        if self.previous is not None:
            x = x+self.previous(torch.where(t[:, 3] >= 0, t[:, 3], 362))
        h = self.sequence(x, src_key_padding_mask=~mask)
        pooled = []
        edges = self.bins+[10**9]
        for lo, hi in zip(edges, edges[1:]):
            keep = mask & (self.own >= lo) & (self.own < hi)
            pooled.append((h*keep[..., None]).sum(1)/keep.sum(1, keepdim=True).clamp_min(1))
        return F.normalize(self.output(torch.cat(pooled, -1)), dim=-1, eps=1e-8)


def load_tokens(config, device):
    out = Path(config['output_dir'])
    plan = read(out/'plan.json')
    signature = sha(out/'plan.json')
    with np.load(out/'tokens.npz', allow_pickle=False) as a:
        if str(a['signature']) != signature:
            raise ValueError('Token cache does not match plan')
        arrays = {k: a[k] for k in ('tokens', 'ok', 'split', 'player')}
    tokens = torch.as_tensor(arrays['tokens'], device=device)
    groups = {}
    for code, name in enumerate(('train', 'validation', 'final')):
        idx = np.flatnonzero((arrays['split'] == code) & arrays['ok'])
        owner = arrays['player'][idx]
        groups[name] = [idx[owner == j] for j in range(owner.max()+1)]
    return tokens, groups, plan, signature


@torch.inference_mode()
def embed(model, tokens, indices, batch=2048):
    model.eval()
    vectors, ranks = [], []
    for i in range(0, len(indices), batch):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=tokens.is_cuda):
            e = model(tokens[torch.as_tensor(indices[i:i+batch], device=tokens.device)])
            e = e.float()
            ranks.append(F.softmax(model.rank(e).float(), -1).cpu().numpy())
        vectors.append(F.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(vectors), np.concatenate(ranks)


def pool_arrays(model, tokens, players):
    """[players, games, d] embeddings and [players, games, 10] rank probabilities in plan order."""
    counts = {len(p) for p in players}
    if len(counts) != 1:
        raise ValueError('Held-out pool needs equal games per player')
    flat = np.concatenate(players)
    v, r = embed(model, tokens, flat)
    return v.reshape(len(players), -1, v.shape[-1]), r.reshape(len(players), -1, r.shape[-1])


def normalize(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError('Degenerate player center')
    return x/norm


def score_pool(vectors, ranks, pool, references, query_games, rank_weight=0.):
    """Cosine to player centers, minus rank_weight * |expected rank difference| (rank in 0..9 steps)."""
    ids = np.asarray([p['player_id'] for p in pool])
    offset = vectors.shape[1]-max(query_games)
    ref = normalize(vectors[:, :references].astype(np.float64).mean(1))
    expected = np.arange(len(RANKS))
    ref_rank = ranks[:, :references].mean(1)@expected
    rows = []
    for count in query_games:
        query = normalize(vectors[:, offset:offset+count].astype(np.float64).mean(1))
        query_rank = ranks[:, offset:offset+count].mean(1)@expected
        sim = query@ref.T-rank_weight*np.abs(query_rank[:, None]-ref_rank[None])
        for i, p in enumerate(pool):
            order = np.lexsort((ids, -sim[i]))
            rank = int(np.flatnonzero(order == i)[0])+1
            rows.append({'player_id': p['player_id'], 'num_games': count, 'rank': rank,
                         'score': math.exp(-(rank-1)) if rank <= 5 else 0.,
                         'top1': int(rank == 1), 'top5': int(rank <= 5),
                         'primary': count == p['primary_query_games'], 'top5_ids': ids[order[:5]].tolist()})
    return rows


def summarize(rows, query_games):
    def m(rs):
        return {k: float(np.mean([r[k] for r in rs])) for k in ('score', 'top1', 'top5')}
    primary = [r for r in rows if r['primary']]
    return {'primary': m(primary), 'all_query_sizes': m(rows),
            'all_by_query_games': {str(c): m([r for r in rows if r['num_games'] == c]) for c in query_games}}


def rank_accuracy(ranks, pool, references):
    truth = np.asarray([RANKS.index(p['stratum']) for p in pool])
    expected = ranks[:, :references].mean(1)@np.arange(len(RANKS))
    single = ranks.argmax(-1)
    return {'player_mae_steps': float(np.abs(expected-truth).mean()),
            'player_within1': float(np.mean(np.abs(np.rint(expected)-truth) <= 1)),
            'single_game_top1': float(np.mean(single == truth[:, None]))}


def reference_players(groups, references):
    """Candidate-pool players restricted to reference games; their query games must stay unseen."""
    return [player[:references] for name in ('validation', 'final') for player in groups[name]]


def official_players(path, tokens):
    """Append official candidate games after the local tokens; returns extended tokens and players."""
    with np.load(path, allow_pickle=False) as a:
        extra, owner = a['tokens'], a['owner']
    start = len(tokens)
    players = [np.flatnonzero(owner == j)+start for j in np.unique(owner)]
    return torch.cat([tokens, torch.as_tensor(extra, device=tokens.device)]), players


def assignment_score(vectors, pool, references):
    """One primary question per player under the one-to-one assumption; other ranks keep cosine order."""
    n = len(pool)
    ref = normalize(vectors[:, :references].astype(np.float64).mean(1))
    query = normalize(np.stack([vectors[i, references:references+p['primary_query_games']].astype(np.float64).mean(0)
                                for i, p in enumerate(pool)]))
    sim = query@ref.T
    assigned = linear_sum_assignment(-sim)[1]
    scores = []
    for i in range(n):
        order = [assigned[i]]+[j for j in np.argsort(-sim[i]) if j != assigned[i]]
        rank = order.index(i)+1
        scores.append(math.exp(-(rank-1)) if rank <= 5 else 0.)
    return {'score': float(np.mean(scores)), 'assignment_accuracy': float(np.mean(assigned == np.arange(n)))}


def train_arm(config, name, tokens, groups, plan, signature, resume=False):
    arm = {**config['defaults'], **config['arms'][name]}
    device = tokens.device
    directory = Path(config['output_dir'])/'arms'/name
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config['seed']); rng = random.Random(config['seed'])
    players = [g for g in groups['train'] if len(g) >= arm['games_per_player']]
    labels = [plan['train'][j]['rank'] for j, g in enumerate(groups['train']) if len(g) >= arm['games_per_player']]
    base = len(players)
    if arm.get('include_references'):
        # Official candidates carry no rank, so their rank loss is masked here too.
        extra = reference_players(groups, config['reference_games'])
        if arm.get('official_candidates'):
            tokens, official = official_players(arm['official_candidates'], tokens)
            extra += official
        players += extra
        labels += [-100]*len(extra)
    player_rank = torch.as_tensor(labels, device=device)
    boosted = arm.get('reference_players_per_batch', 0)
    model = TokenEncoder(arm, len(players), config['max_decisions']).to(device)
    objective = GE2ELoss().to(device)
    with torch.no_grad():
        objective.raw_scale.fill_(10)
    parameters = list(model.parameters())+list(objective.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=arm['learning_rate'], weight_decay=arm['weight_decay'])
    steps, warmup = arm['steps'], arm['warmup']
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s+1)/warmup)*0.5*(1+math.cos(math.pi*min(s, steps)/steps)))
    p, m = arm['players_per_batch'], arm['games_per_player']
    start, history, best = 0, [], -1.
    if (directory/'last.pt').exists():
        if not resume:
            raise FileExistsError('Training exists; use --resume')
        state = torch.load(directory/'last.pt', map_location='cpu', weights_only=False)
        if state['signature'] != signature or state['arm'] != arm:
            raise ValueError('Checkpoint provenance mismatch')
        model.load_state_dict(state['model']); objective.load_state_dict(state['objective'])
        optimizer.load_state_dict(state['optimizer']); schedule.load_state_dict(state['schedule'])
        rng.setstate(state['python_rng']); torch.set_rng_state(state['torch_rng'])
        start, best, history = state['step'], state['best'], state['history']
    validation = plan['validation']
    started = time.perf_counter()
    for step in range(start+1, steps+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        chosen = (rng.sample(range(base), p-boosted)+rng.sample(range(base, len(players)), boosted)
                  if boosted else rng.sample(range(len(players)), p))
        indices = [int(i) for j in chosen for i in rng.sample(list(players[j]), m)]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            e = model(tokens[torch.as_tensor(indices, device=device)]).float()
            e = F.normalize(e, dim=-1)
            metric = objective(e.reshape(p, m, -1))
            target = torch.as_tensor(chosen, device=device).repeat_interleave(m)
            ce = F.cross_entropy(arm['classifier_scale']*e@F.normalize(model.classifier, dim=-1).T, target)
            # rank_weight 0 trains a detached probe; >0 lets rank supervision shape the embedding.
            rank_input = e if arm['rank_weight'] > 0 else e.detach()
            rank_ce = F.cross_entropy(model.rank(rank_input).float(), player_rank[target], ignore_index=-100)
            loss = metric+arm['ce_weight']*ce+(arm['rank_weight'] or 1.)*rank_ce
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(parameters, 5)):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step(); schedule.step()
        if step % 100 == 0:
            history.append({'step': step, 'ge2e': metric.item(), 'player_ce': ce.item(), 'rank_ce': rank_ce.item()})
        if step % 500 == 0:
            print(f"{name} step={step} ge2e={float(metric):.3f} ce={float(ce):.3f} rank={float(rank_ce):.3f} "
                  f"{(time.perf_counter()-started)/(step-start):.3f}s/step", flush=True)
        if step % arm['validate_every'] == 0 or step == steps:
            v, r = pool_arrays(model, tokens, groups['validation'])
            result = summarize(score_pool(v, r, validation, config['reference_games'], config['query_games']),
                               config['query_games'])
            score = result['all_query_sizes']['score']
            history.append({'step': step, 'validation_all_sizes': score})
            improved = score > best
            best = max(best, score)
            state = {'signature': signature, 'arm': arm, 'name': name, 'step': step, 'model': model.state_dict(),
                     'objective': objective.state_dict(), 'optimizer': optimizer.state_dict(),
                     'schedule': schedule.state_dict(), 'history': history, 'best': best,
                     'python_rng': rng.getstate(), 'torch_rng': torch.get_rng_state(), 'players': len(players)}
            atomic_checkpoint(directory/'last.pt', state)
            if improved:
                atomic_checkpoint(directory/'best.pt', state)
            print(f"{name} step={step} validation={score:.4f} best={best:.4f}", flush=True)
    return finish_arm(config, name, tokens, groups, plan)


def finish_arm(config, name, tokens, groups, plan):
    """Choose rank_weight on validation, then score the scale400 pool once with and without it."""
    directory = Path(config['output_dir'])/'arms'/name
    state = torch.load(directory/'best.pt', map_location='cpu', weights_only=False)
    model = TokenEncoder(state['arm'], state['players'], config['max_decisions']).to(tokens.device)
    model.load_state_dict(state['model'])
    final, _ = held_out(config)
    refs, queries = config['reference_games'], config['query_games']
    v, r = pool_arrays(model, tokens, groups['validation'])
    grid = {}
    for w in config['rank_weight_grid']:
        grid[str(w)] = summarize(score_pool(v, r, plan['validation'], refs, queries, w), queries)['all_query_sizes']
    chosen = max(config['rank_weight_grid'], key=lambda w: (grid[str(w)]['score'], -w))
    fv, fr = pool_arrays(model, tokens, groups['final'])
    plain_rows = score_pool(fv, fr, final['players'], refs, queries)
    rerank_rows = score_pool(fv, fr, final['players'], refs, queries, chosen)
    result = {'arm': name, 'config': state['arm'], 'checkpoint_step': state['step'], 'train_players': state['players'],
              'validation': {'rank_weight_grid': grid, 'chosen_rank_weight': chosen,
                             'rank_estimate': rank_accuracy(r, plan['validation'], refs),
                             'assignment': assignment_score(v, plan['validation'], refs)},
              'final_scale400': {'plain': summarize(plain_rows, queries),
                                 'assignment': assignment_score(fv, final['players'], refs),
                                 'rank_reranked': summarize(rerank_rows, queries),
                                 'rank_estimate': rank_accuracy(fr, final['players'], refs)}}
    save(directory/'result.json', result)
    save(directory/'final_predictions.json', {'plain': plain_rows, 'rank_reranked': rerank_rows})
    write_report(config)
    return result


def write_report(config):
    out = Path(config['output_dir'])
    rows = []
    for name in config['arms']:
        path = out/'arms'/name/'result.json'
        if path.exists():
            rows.append(read(path))
    lines = ['# Task 1：全量訓練、決策長度與棋力重排', '',
             'validation 為 200 位新玩家（每級 20 人，100 盤 reference＋20 盤 query，四種查詢盤數共 800 題），'
             '只用於選 checkpoint 與棋力重排權重 λ。scale400 為先前 400 人代理池，玩家與棋局順序完全相同，'
             '主評估 400 題可直接與舊模型 0.412655 對照；不據此調參。', '',
             '| 分支 | 訓練玩家 | 步數 | val 全盤數 | λ | val 重排後 | scale400 主評估 | scale400 重排後 | Top-1 重排後 | 5／10／15／20 盤（重排後，配對） | 棋力 MAE（級） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in rows:
        grid, w = r['validation']['rank_weight_grid'], r['validation']['chosen_rank_weight']
        f = r['final_scale400']
        sizes = '／'.join(f"{f['rank_reranked']['all_by_query_games'][str(c)]['score']:.3f}" for c in config['query_games'])
        lines.append(f"| {r['arm']} | {r['train_players']} | {r['checkpoint_step']} | {grid['0']['score']:.4f} | {w} | "
                     f"{grid[str(w)]['score']:.4f} | {f['plain']['primary']['score']:.4f} | "
                     f"{f['rank_reranked']['primary']['score']:.4f} | {f['rank_reranked']['primary']['top1']:.2%} | "
                     f"{sizes} | {f['rank_estimate']['player_mae_steps']:.2f} |")
    lines += ['', '一對一指派（主評估每人一題）：', '',
              '| 分支 | val 指派後 | scale400 指派後 | scale400 指派正確率 |', '|---|---:|---:|---:|']
    for r in rows:
        if 'assignment' in r['final_scale400']:
            a, b = r['validation']['assignment'], r['final_scale400']['assignment']
            lines.append(f"| {r['arm']} | {a['score']:.4f} | {b['score']:.4f} | {b['assignment_accuracy']:.2%} |")
    lines += ['', '`include_references` 分支把 validation 與 scale400 的 100 盤 reference 加入訓練，查詢棋譜不進訓練，'
              '模擬使用官方候選庫；此時兩個池都不再是未見玩家，分數不能與未見玩家分支視為同一種泛化。',
              '', '舊模型（32 位訓練玩家、12 手）scale400 主評估 0.412655；配對 5／10／15／20 盤 0.257／0.400／0.482／0.551。',
              '棋力重排：分數 = cos − λ·|查詢與候選的期望棋力差（級）|；棋力由 rank head 從棋譜預測，不讀真實 rank。',
              'rank_weight=0 的分支只訓練不回傳梯度的 rank probe；>0 時棋力監督會影響棋局向量。', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def run(config, arms=None, resume=False):
    torch.set_num_threads(4)
    device = torch.device(config['device'])
    tokens, groups, plan, signature = load_tokens(config, device)
    return [train_arm(config, name, tokens, groups, plan, signature, resume)
            if not (Path(config['output_dir'])/'arms'/name/'best.pt').exists() or resume
            else finish_arm(config, name, tokens, groups, plan)
            for name in (arms or config['arms'])]
