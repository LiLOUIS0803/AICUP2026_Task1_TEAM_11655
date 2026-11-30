"""Final v2 file = <base file> with the original PRIVATE rows taken from the re-scored original-800 file.

The original public rows (official public score 1.0, results/big1/submission_knn3_assign.csv) and the pub2 / priv2 rows
stay exactly as in the base file. Checks the question order against the official sample, that every row holds five
distinct candidates of its own pool, and prints the original-private questions whose top-1 changed.
File names are relative to results/both2; run from the repository root:
python -m experiments.stylometry.both_merge_orig submission_player_v2_q7w3q5w2_match.csv original800_val7.csv \
    submission_player_v2_q7w3q5w2_match_orig2.csv
"""
import sys

import pandas as pd

ROOT = 'experiments/stylometry/results/both2/'
TESTS = 'task1/tests_v2/tests/'
DELIVERED = 'experiments/stylometry/results/big1/submission_knn3_assign.csv'


def main(base_name, orig_name, out_name):
    base = pd.read_csv(ROOT+base_name).set_index('question_id')
    new = pd.read_csv(ROOT+orig_name).set_index('question_id')
    sample = pd.read_csv(TESTS+'sample_submission_player_v2.csv')
    delivered = pd.read_csv(DELIVERED).set_index('question_id')
    out = base.copy()
    priv = [q for q in out.index if q.startswith('priv_')]
    pub = [q for q in out.index if q.startswith('pub_')]
    assert len(priv) == 400 and len(pub) == 400 and set(priv) <= set(new.index)
    out.loc[priv] = new.loc[priv]
    out = out.loc[sample['question_id']].reset_index()
    assert list(out.columns) == list(sample.columns)
    pools = {}
    for name, tag in (('candidates', ''), ('candidates2', '2')):
        for split, p in (('public', 'pub'), ('private', 'priv')):
            pools[p+tag] = set(pd.read_csv(f'{TESTS}player_identification_{name}_{split}.csv',
                                           usecols=['player_id'])['player_id'])
    for row in out.itertuples(index=False):
        top = list(row[1:])
        assert len(set(top)) == 5 and set(top) <= pools[row[0].split('_')[0]], row[0]
    o = out.set_index('question_id')
    new_rows = [q for q in o.index if q.startswith(('pub2', 'priv2'))]
    print('rows', len(out), '| original public rows identical to the delivered 1.0 file',
          o.loc[pub].equals(delivered.loc[pub]), '| new-set rows identical to the base file',
          o.loc[new_rows].equals(base.loc[new_rows]))
    changed = [q for q in priv if o.at[q, 'top_1'] != delivered.at[q, 'top_1']]
    print('original private: top-1 changed in', len(changed), 'questions; whole row changed in',
          int((o.loc[priv] != delivered.loc[priv]).any(axis=1).sum()))
    out.to_csv(ROOT+out_name, index=False)
    print('Wrote', ROOT+out_name)


if __name__ == '__main__':
    main(*sys.argv[1:4])
