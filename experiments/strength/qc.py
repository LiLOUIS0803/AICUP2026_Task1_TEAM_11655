"""Enforce the whole-pilot 5% QC quota, while calibrating on train only."""
import json
from pathlib import Path
import time
from .data import save,select_games

def ensure_quota(config,records):
    # Imported just before fitting: no test predictions have been computed.
    from .run import stability_sample,compare,stable
    from .engine import Engine
    out=Path(config['output_dir'])
    sample=stability_sample(records,config)
    current=json.loads((out/'pilot_stability.json').read_text())
    if current['n']>=len(sample): return
    plan=json.loads((out/'pilot_plan.json').read_text())
    ledger_path=out/'pilot_budget.json';ledger=json.loads(ledger_path.read_text())
    smoke=json.loads((out/'smoke_summary.json').read_text())
    extra=len(sample)-current['n']
    high_cost=smoke.get('high_search_seconds_per_decision',smoke['seconds_per_decision']*config['high_visits']/config['visits'])
    estimate=extra*high_cost*1.2
    if ledger['spent_seconds']+estimate>plan['available_seconds']:
        raise RuntimeError('Remaining analysis budget cannot support the full 5% QC quota; classification withheld')
    rows=select_games(config,players_cap=plan['players_cap_per_class'],games_cap=plan['games_cap'])
    start=time.perf_counter();engine=Engine(config);result=None
    try:
        print(f"QC quota: {current['n']} -> {len(sample)} train positions (5% of ALL pilot decisions); reusing prior cached searches",flush=True)
        deadline=start+plan['available_seconds']-ledger['spent_seconds']
        result=compare(engine,rows,sample,config['high_visits'],'pilot_stability',deadline=deadline)
    finally:
        engine.close()
        elapsed=time.perf_counter()-start
        ledger['spent_seconds']+=elapsed;save(ledger_path,ledger)
        summary=json.loads((out/'pilot_summary.json').read_text())
        summary['elapsed_seconds']+=elapsed
        if result is None: summary.update(stable=False,qc_incomplete=True)
        save(out/'pilot_summary.json',summary)
    summary['stability']=result
    summary['stability_fraction_of_all_decisions']=len(sample)/max(len(records),1)
    summary['stability_sample_source']='train only; quota denominator is all pilot decisions'
    summary['stable']=stable(result,config) and summary['failure_fraction']<=config['max_failure_fraction']
    save(out/'pilot_summary.json',summary)
    if not summary['stable']:
        raise RuntimeError('Expanded search-stability gate failed; classification withheld')
