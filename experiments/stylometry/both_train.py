"""Both-color GE2E training and v2-style evaluation (10 candidate games, 1-5 query games, no assignment).

python -m experiments.stylometry.both_train [--arms a b] [--baseline checkpoint ...]
"""
import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .big_train import TokenEncoder, embed
from .both_data import side_tokens
from .model import GE2ELoss
from .pipeline import atomic_checkpoint
from .scale_data import read, save, sha

KS = (1, 2, 3)


def load(config, device):
    out = Path(config['output_dir'])
    plan, signature = read(out/'plan.json'), sha(out/'plan.json')
    with np.load(out/'tokens.npz', allow_pickle=False) as a:
        if str(a['signature']) != signature:
            raise ValueError('Token cache does not match plan')
        tokens, ok = torch.as_tensor(a['tokens'], device=device), a['ok']
    cursor = 0
    def take(n):
        nonlocal cursor
        cursor += n
        return np.arange(cursor-n, cursor)
    train = [i[ok[i]] for i in (take(len(p['games'])) for p in plan['train'])]
    pools = {}
    for name, pool in plan['pools'].items():
        candidates = np.stack([take(len(p['games'])) for p in pool['candidates']])
        ids = [p['player_id'] for p in pool['candidates']]
        questions = [take(len(q['games'])) for q in pool['questions']]
        answers = np.asarray([ids.index(q['answer']) for q in pool['questions']])
        pools[name] = {'ids': np.asarray(ids), 'candidates': candidates, 'questions': questions, 'answers': answers}
    return tokens, train, pools, plan, signature


TESTS = Path('task1/tests_v2/tests')
EXTRA = {'original': ('candidates_public', 'candidates_private'),
         'candidates2': ('candidates2_public', 'candidates2_private')}


def _side(task):
    sgf, color, config = task
    return side_tokens(sgf, None, color, config)


def extra_players(config, name):
    """Labeled official candidate games as extra training players: tokens [n, 5, D] and per-player row lists."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    path = Path(config['output_dir'])/f'extra_{name}.npz'
    if not path.exists():
        df = pd.concat([pd.read_csv(TESTS/f'player_identification_{f}.csv', keep_default_na=False) for f in EXTRA[name]])
        colors = df['color'] if 'color' in df else ['B']*len(df)
        tasks = [(s, c, config) for s, c in zip(df['sgf_content'], colors)]
        with ProcessPoolExecutor(config['workers']) as pool:
            tokens = np.stack(list(pool.map(_side, tasks, chunksize=200)))
        np.savez(path, tokens=tokens, player=df['player_id'].to_numpy().astype(str))
    with np.load(path, allow_pickle=False) as a:
        tokens, player = a['tokens'], a['player']
    return tokens, [np.flatnonzero(player == p) for p in np.unique(player)]


def similarities(vectors, colors, pool, ks=KS):
    """Per question x candidate scores: centroid cosine and mean k-nearest-candidate-game cosine."""
    cand = torch.as_tensor(vectors[pool['candidates']])  # [P, G, d]
    centers = F.normalize(cand.double().mean(1), dim=-1)
    flat = cand.reshape(-1, cand.shape[-1])
    out = {'centroid': [], **{f'knn{k}': [] for k in ks}, **{f'same{k}': [] for k in ks}}
    cand_color = torch.as_tensor(colors[pool['candidates']])
    for q in pool['questions']:
        v = torch.as_tensor(vectors[q])
        out['centroid'].append(F.normalize(v.double().mean(0), dim=-1)@centers.T)
        cos = (v@flat.T).reshape(len(q), *cand.shape[:2])
        for k in ks:
            out[f'knn{k}'].append(cos.topk(k, dim=2).values.mean(2).mean(0).double())
            # Same-color neighbours only; a candidate lacking that color falls back to all its games.
            same = cand_color[None] == torch.as_tensor(colors[q])[:, None, None]
            masked = torch.where(same, cos, torch.full_like(cos, -2.))
            enough = same.sum(2, keepdim=True) >= k
            pick = torch.where(enough, masked, cos)
            out[f'same{k}'].append(pick.topk(k, dim=2).values.mean(2).mean(0).double())
    return {name: torch.stack(rows).numpy() for name, rows in out.items()}


def zscore(x):
    return (x-x.mean(1, keepdims=True))/x.std(1, keepdims=True)


def ranking(similarity, pool):
    """Exponential score, Top-1 and Top-5 against possibly repeated answers; ties by player ID."""
    rows = []
    for i, answer in enumerate(pool['answers']):
        order = np.lexsort((pool['ids'], -similarity[i]))
        rank = int(np.flatnonzero(order == answer)[0])+1
        rows.append((math.exp(-(rank-1)) if rank <= 5 else 0., rank == 1, rank <= 5, len(pool['questions'][i])))
    rows = np.asarray(rows, dtype=float)
    by = {str(int(n)): float(rows[rows[:, 3] == n, 0].mean()) for n in np.unique(rows[:, 3])}
    return {'score': float(rows[:, 0].mean()), 'top1': float(rows[:, 1].mean()), 'top5': float(rows[:, 2].mean()),
            'by_query_games': by}


def evaluate(model, tokens, pools):
    colors = tokens[:, 4, 0].cpu().numpy()
    result = {}
    for name, pool in pools.items():
        used = np.concatenate([pool['candidates'].reshape(-1), *pool['questions']])
        vectors = np.zeros((len(tokens), model.output[-1].out_features), dtype=np.float32)
        vectors[used] = embed(model, tokens, used)[0]
        sims = similarities(vectors, colors, pool)
        methods = dict(sims)
        for k in KS:
            methods[f'knn{k}+centroid'] = zscore(sims[f'knn{k}'])+.5*zscore(sims['centroid'])
            methods[f'same{k}+centroid'] = zscore(sims[f'same{k}'])+.5*zscore(sims['centroid'])
        result[name] = {m: ranking(s, pool) for m, s in methods.items()}
    return result


def train_arm(config, name, tokens, train, pools, plan, signature, resume=False):
    arm = {**config['defaults'], **config['arms'][name]}
    device = tokens.device
    directory = Path(config['output_dir'])/'arms'/name
    directory.mkdir(parents=True, exist_ok=True)
    seed = arm.get('seed', config['seed'])
    torch.manual_seed(seed); rng = random.Random(seed)
    players = [g for g in train if len(g) >= arm['games_per_player']]
    for extra in arm.get('extra', []):
        t, groups = extra_players(config, extra)
        players += [g+len(tokens) for g in groups if len(g) >= arm['games_per_player']]
        tokens = torch.cat([tokens, torch.as_tensor(t, device=device)])
    model = TokenEncoder(arm, len(players), config['max_decisions']).to(device)
    if (arm['decisions'] if isinstance(arm['decisions'], int) else 68) > config['max_decisions']:
        raise ValueError('Arm needs more decisions than were extracted')
    objective = GE2ELoss().to(device)
    with torch.no_grad():
        objective.raw_scale.fill_(10)
    parameters = list(model.parameters())+list(objective.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=arm['learning_rate'], weight_decay=arm['weight_decay'])
    steps, warmup = arm['steps'], arm['warmup']
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s+1)/warmup)*0.5*(1+math.cos(math.pi*min(s, steps)/steps)))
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
    started = time.perf_counter()
    for step in range(start+1, steps+1):
        if step > arm.get('stop_at', steps):
            break  # short ablation run on the full-length schedule
        model.train(); optimizer.zero_grad(set_to_none=True)
        chosen = rng.sample(range(len(players)), p)
        indices = [int(i) for j in chosen for i in rng.sample(list(players[j]), m)]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            e = F.normalize(model(tokens[torch.as_tensor(indices, device=device)]).float(), dim=-1)
            metric = objective(e.reshape(p, m, -1))
            target = torch.as_tensor(chosen, device=device).repeat_interleave(m)
            ce = F.cross_entropy(arm['classifier_scale']*e@F.normalize(model.classifier, dim=-1).T, target)
            loss = metric+arm['ce_weight']*ce
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
        loss.backward()
        if not torch.isfinite(torch.nn.utils.clip_grad_norm_(parameters, 5)):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step(); schedule.step()
        if step % 500 == 0:
            history.append({'step': step, 'ge2e': metric.item(), 'player_ce': ce.item()})
            print(f"{name} step={step} ge2e={metric.item():.3f} ce={ce.item():.3f} "
                  f"{(time.perf_counter()-started)/(step-start):.3f}s/step", flush=True)
        if step % arm['validate_every'] == 0 or step == steps:
            # Checkpoints are chosen on the validation pool only, by one fixed method.
            score = evaluate(model, tokens, {'validation': pools['validation']})['validation'][config['select_method']]['score']
            history.append({'step': step, 'validation': score})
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
    return finish(config, directory/'best.pt', name, tokens, pools)


def finish(config, checkpoint, name, tokens, pools):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = TokenEncoder(state['arm'], state['players'], _decisions(state)).to(tokens.device)
    model.load_state_dict(state['model'])
    result = {'arm': name, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
              'step': state['step'], 'train_players': state['players'], 'pools': evaluate(model, tokens, pools)}
    out = Path(config['output_dir'])/'results'
    out.mkdir(exist_ok=True)
    save(out/f'{name}.json', result)
    write_report(config)
    return result


def _decisions(state):
    # Position table size is the model's max_decisions; big1 models used 128, both-color models 64.
    return state['model']['position.weight'].shape[0]


def write_report(config):
    out = Path(config['output_dir'])
    rows = [read(p) for p in sorted((out/'results').glob('*.json'))]
    methods = ['centroid', 'knn1', 'knn2', 'knn3', 'knn1+centroid', 'knn2+centroid', 'same1+centroid', 'same2+centroid']
    lines = ['# Task 1 v2：雙色模型與新格式本地評估', '',
             '每位候選人 10 盤（黑白混合），400 題，查詢 1／2／3／5 盤各 100 題；答案可重複，也有候選人不是任何題目的答案。'
             '玩家為 big1 validation（200 人）與 scale400（400 人），未參與雙色訓練，'
             '且他們出現過的對局（任一方）都從訓練移除。checkpoint 只用 validation 的 '
             f"`{config['select_method']}` 挑選。", '',
             '| 模型 | 池 | '+' | '.join(methods)+' | 1／2／3／5 盤（knn2+centroid） |',
             '|---|---|'+'---:|'*len(methods)+'---|']
    for r in rows:
        for pool, res in r['pools'].items():
            sizes = '／'.join(f"{v:.3f}" for _, v in sorted(res['knn2+centroid']['by_query_games'].items(), key=lambda x: int(x[0])))
            lines.append(f"| {r['arm']} | {pool} | "+' | '.join(f"{res[m]['score']:.4f}" for m in methods)+f" | {sizes} |")
    lines += ['', 'knn k：每盤查詢棋譜對候選人最相近 k 盤的 cosine 平均；same：只比對同執色的候選棋譜，該色不足 k 盤時改用全部。'
              '+centroid 為 z-score 後加 0.5 倍中心向量分數。', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', default='experiments/stylometry/both.json')
    parser.add_argument('--arms', nargs='*')
    parser.add_argument('--baseline', nargs='*', default=[], help='evaluate existing checkpoints without training')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = read(args.config)
    torch.set_num_threads(4)
    tokens, train, pools, plan, signature = load(config, torch.device(config['device']))
    for path in args.baseline:
        finish(config, Path(path), 'baseline_'+Path(path).parent.name, tokens, pools)
    for name in (config['arms'] if args.arms is None else args.arms):
        train_arm(config, name, tokens, train, pools, plan, signature, args.resume)


if __name__ == '__main__':
    main()
