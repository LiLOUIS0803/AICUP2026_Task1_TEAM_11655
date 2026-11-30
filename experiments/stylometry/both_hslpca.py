"""Compressed profile blocks for HumanSL: the played-cell vector under another rank profile (both_hslx: 9d, 10k)
minus the one under the 1d profile, projected on its leading principal directions. A full-width block costs about
87 GB for all sets; 64 directions per profile cost a sixth of that.

--fit: directions from a sample of the pilot's train set (results/both2/semove_hslx) ->
       results/both2/hsl_profile_pca.npz (r9, w10: [384, 128], leading direction first). Second moments are not
       centred, so a pass or an empty slot (all zeros) stays zero after the projection.
--view K: results/both2/semove_hslx_p<K> for the pilot sets: links to the scalars and the played-cell block plus
       {set}_x_prof.npy [G, 64, 384] = [(r9 - cell) @ V_r9[:, :K] | (w10 - cell) @ V_w10[:, :K] | zeros] (padded to
       the block width so both_setrain reads it as the arm "pt+prof" without changes).
python -m experiments.stylometry.both_hslpca --fit --view 64
"""
import argparse
from pathlib import Path

import numpy as np
import torch

X = Path('experiments/stylometry/results/both2/semove_hslx')
BASIS = Path('experiments/stylometry/results/both2/hsl_profile_pca.npz')
PROFILES = ('r9', 'w10')
C = 384


def fit(games=15000, seed=0):
    cell = np.load(X/'train_pt_trunk.npy', mmap_mode='r')
    rows = np.sort(np.random.default_rng(seed).choice(len(cell), min(len(cell), games), replace=False))
    c = torch.as_tensor(np.asarray(cell[rows], np.float32)).reshape(-1, C)
    keep = c.abs().sum(1) > 0
    out = {}
    for p in PROFILES:
        v = torch.as_tensor(np.asarray(np.load(X/f'train_{p}_trunk.npy', mmap_mode='r')[rows], np.float32)).reshape(-1, C)
        d = (v-c)[keep].double()
        w, vec = torch.linalg.eigh(d.T@d/len(d))
        w, vec = w.flip(0), vec.flip(1)
        share = (w.cumsum(0)/w.sum()).numpy()
        print(f'{p}: {len(d)} positions, |difference| / |cell| {float(d.norm(dim=1).mean()/c[keep].norm(dim=1).mean()):.3f}, '
              'energy kept by 16 / 32 / 64 / 96 / 128 directions '
              + ' / '.join(f'{share[k-1]:.3f}' for k in (16, 32, 64, 96, 128)), flush=True)
        out[p] = vec[:, :128].float().numpy()
    np.savez(BASIS, **out)
    print('wrote', BASIS, flush=True)


def view(k, sets=('local', 'official', 'train', 'train2')):
    basis = np.load(BASIS)
    device = torch.device('cuda')
    proj = [torch.as_tensor(basis[p][:, :k], device=device) for p in PROFILES]
    d = X.with_name(f'{X.name}_p{k}')
    d.mkdir(parents=True, exist_ok=True)
    for s in sets:
        cell = np.load(X/f'{s}_pt_trunk.npy', mmap_mode='r')
        blocks = [np.load(X/f'{s}_{p}_trunk.npy', mmap_mode='r') for p in PROFILES]
        out = np.lib.format.open_memmap(d/f'{s}_x_prof.npy', 'w+', np.float16, cell.shape)
        for lo in range(0, len(cell), 2048):
            c = torch.as_tensor(np.asarray(cell[lo:lo+2048], np.float32), device=device)
            red = torch.cat([(torch.as_tensor(np.asarray(b[lo:lo+2048], np.float32), device=device)-c)@v
                             for b, v in zip(blocks, proj)], -1)
            out[lo:lo+2048, :, :red.shape[-1]] = red.half().cpu().numpy()
        out.flush()
        links = {f'{s}_{name}.npy': f'{s}_{name}.npy' for name in ('scalars', 'pt_trunk', 'index', 'pt_index')}
        links[f'{s}_x_index.npy'] = f'{s}_index.npy'
        for link, target in links.items():
            if not (d/link).exists():
                (d/link).symlink_to((X/target).resolve())
        print('view', d, s, cell.shape, flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--view', type=int, nargs='*', default=[])
    args = parser.parse_args()
    if args.fit:
        fit()
    for k in args.view:
        view(k)


if __name__ == '__main__':
    main()
