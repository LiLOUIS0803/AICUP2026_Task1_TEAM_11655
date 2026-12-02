"""Architecture-only stand-in for the --init checkpoint of scripts/train_final.sh.

both_setrain --scratch reads only two things from --init: the architecture dict ('arm') and the size of the move
position table ('position.weight', 64 rows); every weight is initialised at random. During the competition --init
pointed to the earlier both-colour model results/both1/arms/both64_opp_long/best.pt; this script writes a file with
the same 'arm' and table size and no trained weights, so the final models are built exactly as they were.
"""
from pathlib import Path

import torch

ARM = {'width': 128, 'heads': 4, 'layers': 2, 'embedding': 128, 'dropout': 0.1, 'players_per_batch': 64,
       'games_per_player': 4, 'learning_rate': 0.001, 'weight_decay': 0.01, 'warmup': 500, 'steps': 24000,
       'validate_every': 1000, 'ce_weight': 1.0, 'classifier_scale': 16, 'decisions': 64, 'pool_bins': [0, 16, 32],
       'color': True, 'previous_white': True}
path = Path('experiments/stylometry/results/both1/arms/both64_opp_long/best.pt')
if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'arm': ARM, 'model': {'position.weight': torch.zeros(64, ARM['width'])}}, path)
print(path)
