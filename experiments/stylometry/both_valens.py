"""Ensembles on the validation pool only (200 held-out players, the pool that stays a new-player test when
models are trained with --more), next to the official proxy. Scorer: z(kNN1) + 2 z(centroid) per model + HD.
python -m experiments.stylometry.both_valens --group old a.pt b.pt --group new c.pt d.pt
"""
import argparse

import numpy as np
import torch

from .both_backend import base_score
from .both_review import score_by_size
from .both_semove import OUT as SEM
from .both_setrain import SEEncoder, embed_se, load_se, uses_late
from .both_simulate import official_pools, official_tokens, scores
from .both_train import load
from .scale_data import read


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--group', nargs='+', action='append', required=True, help='name then checkpoints')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--final', action='store_true',
                        help='also score the final pool (400 players); only valid for models trained without --more')
    args = parser.parse_args()
    device = torch.device('cuda')
    config = read('experiments/stylometry/both2.json')
    tokens, _, pools, _, _ = load(config, device)
    tok = tokens.cpu().numpy()
    index = np.load(SEM/'local_index.npy')
    off_tok, player = official_tokens(out=config['output_dir'], decisions=config['max_decisions'])
    sets = {'validation': (pools['validation'], 'local')}
    for seed in range(args.seeds):
        for name, p in official_pools(player, seed).items():
            sets[name] = (p, 'official')
    for name, *paths in args.group:
        per, vecs = {s: [] for s in sets}, []
        for path in paths:
            ck = torch.load(path, map_location='cpu', weights_only=False)
            m = SEEncoder(ck['arm'], ck['players'], ck['model']['base.position.weight'].shape[0], ck['use_se']).to(device)
            m.load_state_dict(ck['model']); spec = uses_late(ck)
            lv = np.zeros((len(tok), 128), np.float32)
            lv[index] = embed_se(m, tokens[torch.as_tensor(index, device=device)], load_se('local', device, spec))
            ov = embed_se(m, torch.as_tensor(off_tok, device=device), load_se('official', device, spec))
            vecs.append(lv)
            for s, (pool, kind) in sets.items():
                per[s].append(scores(lv if kind == 'local' else ov, tok if kind == 'local' else off_tok, pool))
            single = score_by_size(base_score(per['validation'][-1:]), sets['validation'][0])[0]
            proxy = np.mean([score_by_size(base_score(per[s][-1:]), sets[s][0])[0] for s in sets if s != 'validation'])
            print(f"  {path.replace(chr(92), '/').split('/')[-2]:12s} validation {single:.4f} | official proxy {proxy:.4f}", flush=True)
            del m; torch.cuda.empty_cache()
        tot, by = score_by_size(base_score(per['validation']), sets['validation'][0])
        proxy = np.mean([score_by_size(base_score(per[s]), sets[s][0])[0] for s in sets if s != 'validation'])
        extra = ''
        if args.final:
            fin = [scores(v, tok, pools['final']) for v in vecs]
            singles = ' '.join(f"{score_by_size(base_score([f]), pools['final'])[0]:.4f}" for f in fin)
            extra = f" | final {score_by_size(base_score(fin), pools['final'])[0]:.4f} (singles {singles})"
        print(f"{name}: {len(paths)} models | validation {tot:.4f} | by query games "
              + ' '.join(f'{by[k]:.3f}' for k in sorted(by)) + f" | official proxy {proxy:.4f}{extra}", flush=True)


if __name__ == '__main__':
    main()
