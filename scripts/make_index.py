"""Row-index files that both_hsl reads from results/both2/semove/ to decide which games a feature set holds.

During the competition these files were by-products of the SE-infinity extraction (both_semove / both_more); the
HumanSL pipeline only needs their row order, so this script writes the same arrays without running that network:
  all_index.npy  : token rows of every usable game of every training player (both_semove --sets all)
  more_index.npy : 0 .. n-1 over the rows of more.npz (both_more.extract)
local_index.npy, official_index.npy and questions_index.npy are shipped in splits.zip.
Run from the repository root after scripts/prepare_data.sh:  python scripts/make_index.py
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.stylometry.both_hsl import REL as OUT  # noqa: E402
from experiments.stylometry.both_semove import CONFIG  # noqa: E402

config = json.loads(Path(CONFIG).read_text())
out_dir = Path(config['output_dir'])
OUT.mkdir(parents=True, exist_ok=True)
with np.load(out_dir/'tokens.npz') as a:
    ok = a['ok']
n_train = sum(len(p['games']) for p in json.loads((out_dir/'plan.json').read_text())['train'])
np.save(OUT/'all_index.npy', np.flatnonzero(ok[:n_train]))
with np.load(out_dir/'more.npz', allow_pickle=False) as a:
    n_more = len(a['row'])
np.save(OUT/'more_index.npy', np.arange(n_more))
print(f'all: {int(ok[:n_train].sum())} games, more: {n_more} games -> {OUT}')
