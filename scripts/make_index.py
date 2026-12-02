"""Row-index files that both_hsl reads from results/both2/semove/ to decide which games a feature set holds.

During the competition these files were by-products of the SE-infinity extraction (both_se, both_semove,
both_more); the HumanSL pipeline only needs their row order, so this script writes the same arrays without running
that network:
  local_index.npy     : token rows of the local held-out pools' games (both_se --sets local)
  official_index.npy  : 0 .. n-1 over the official candidate games (both_semove --sets official)
  questions_index.npy : 0 .. n-1 over the official question games (both_semove --sets questions)
  all_index.npy       : token rows of every usable game of every training player (both_semove --sets all)
  more_index.npy      : 0 .. n-1 over the rows of more.npz (both_more.extract)
Run from the repository root after the token caches exist (scripts/prepare_data.sh does).
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.stylometry.both_hsl import REL as OUT  # noqa: E402
from experiments.stylometry.both_se import local_games, official_games, question_games  # noqa: E402
from experiments.stylometry.both_semove import CONFIG  # noqa: E402

config = json.loads(Path(CONFIG).read_text())
out_dir = Path(config['output_dir'])
OUT.mkdir(parents=True, exist_ok=True)
with np.load(out_dir/'tokens.npz') as a:
    ok = a['ok']
n_train = sum(len(p['games']) for p in json.loads((out_dir/'plan.json').read_text())['train'])
with np.load(out_dir/'more.npz', allow_pickle=False) as a:
    n_more = len(a['row'])
index = {'local': np.asarray([r[0] for r in local_games()]),
         'official': np.arange(len(official_games())),
         'questions': np.arange(len(question_games())),
         'all': np.flatnonzero(ok[:n_train]),
         'more': np.arange(n_more)}
for name, rows in index.items():
    np.save(OUT/f'{name}_index.npy', rows)
    print(f'{name}: {len(rows)} games')
print('written to', OUT)
