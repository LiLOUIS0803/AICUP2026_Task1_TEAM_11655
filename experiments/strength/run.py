"""Commands: audit, smoke, pilot, train, all. Run from repository root."""
import argparse
import collections
import json
import math
from pathlib import Path
import random
import time
import numpy as np
from .data import RANKS,audit,split_data,select_games,smoke_selection,save
from .engine import Engine,analyze_games,extract
from .timing import recorded_batch_seconds
from .go import blocks,parse_sgf

def stability_sample(records,config,fraction=None):
    # QC/tuning uses training games only, balanced over rank and phase.
    strata=collections.defaultdict(list)
    for r in records:
        if r["split"]=="train" and r["status"]=="ok": strata[(r["rank"],r["stage"])].append(r)
    rng=random.Random(config["seed"])
    selected=[]
    valid_all=sum(r["status"]=="ok" for r in records)
    training_total=sum(len(v) for v in strata.values())
    target=max(len(strata),round(valid_all*(fraction if fraction is not None else config["stability_fraction"])))
    for key,items in sorted(strata.items()):
        items=sorted(items,key=lambda r:(r["uid"],r["turn"]))
        rng.shuffle(items); n=max(1,round(len(items)*target/max(training_total,1)))
        selected.extend(items[:n])
    return selected

def compare(engine,rows,records,visits,tag,komi=None,deadline=None):
    byuid={r["uid"]:r for r in rows}; grouped=collections.defaultdict(list)
    for r in records: grouped[r["uid"]].append(r)
    pairs=[]
    for uid,original in grouped.items():
        if deadline is not None and time.perf_counter()>=deadline:
            save(Path(engine.config['output_dir'])/(tag+'_partial_pairs.json'),pairs)
            raise TimeoutError('Analysis budget reached during quality-control reanalysis; partial pairs/cache retained')
        positions=[{k:r[k] for k in ("turn","own_index","block_id","stage","block_length","target_total_moves")} for r in original]
        reanalyzed=extract(engine,byuid[uid],visits,positions=positions,komi=komi)
        for low,high in zip(original,reanalyzed):
            pairs.append({"uid":uid,"rank":low["rank"],"stage":low["stage"],"turn":low["turn"],
                "base":low,"reanalysis":high})
    save(Path(engine.config["output_dir"])/(tag+"_pairs.json"),pairs)
    valid=[p for p in pairs if p["reanalysis"]["status"]=="ok"]
    delta=np.array([p["reanalysis"]["score_loss"]-p["base"]["score_loss"] for p in valid])
    loss=np.array([p["reanalysis"]["score_loss"] for p in valid])
    report={"n":len(pairs),"valid":len(valid),"failures":len(pairs)-len(valid),"visits":visits,
        "recorded_batch_seconds":recorded_batch_seconds([p['reanalysis'] for p in valid]),
        "mean_delta":float(delta.mean()) if len(delta) else None,
        "median_absolute_delta":float(np.median(np.abs(delta))) if len(delta) else None,
        "p90_absolute_delta":float(np.quantile(np.abs(delta),.9)) if len(delta) else None,
        "negative_fraction":float((loss<0).mean()) if len(loss) else None,
        "material_negative_fraction_below_minus_0_5":float((loss<-.5).mean()) if len(loss) else None,
        "recommendation_change_fraction":float(np.mean([p["base"]["recommended_move"]!=p["reanalysis"]["recommended_move"] for p in valid])) if valid else None,
        "rank_phase_counts":dict(collections.Counter(f"{p['rank']}/{p['stage']}" for p in valid))}
    save(Path(engine.config["output_dir"])/(tag+".json"),report); return report

def stable(report,config):
    return (report["valid"]>0 and report["failures"]/max(report["n"],1)<=config["max_failure_fraction"]
        and report["p90_absolute_delta"]<=config["stability_p90_max_delta"]
        and report["material_negative_fraction_below_minus_0_5"]<=config["stability_max_material_negative_fraction"])

def run_smoke(config):
    out=Path(config["output_dir"]); rows=smoke_selection(config)
    if (out/"smoke_summary.json").exists():
        # Do not mistake cached extraction speed for new GPU throughput.
        from .features import verify_smoke_features
        verify_smoke_features(config)
        return json.loads((out/"smoke_summary.json").read_text(encoding="utf-8"))
    if not rows: raise RuntimeError("No train games available after split/decontamination")
    save(out/"smoke_selection.json",[{k:v for k,v in r.items() if k!="sgf"} for r in rows])
    start=time.perf_counter(); engine=Engine(config)
    try:
        records,elapsed=analyze_games(engine,rows,"smoke",config["visits"])
        from .features import verify_smoke_features
        verify_smoke_features(config)
        sample=stability_sample(records,config)
        high_start=time.perf_counter()
        stability=compare(engine,rows,sample,config["high_visits"],"smoke_stability")
        high_elapsed=time.perf_counter()-high_start
        sensitivity_start=time.perf_counter()
        sensitivity=compare(engine,rows,sample,config["visits"],"komi_sensitivity",komi=6.5)
        sensitivity_elapsed=time.perf_counter()-sensitivity_start
        # Resume/cache check must NOT run a new search, including when a*=actual.
        before=engine.calls
        first=next((r for r in records if r["status"]=="ok"),None)
        cache_ok=False
        if first:
            row=next(r for r in rows if r["uid"]==first["uid"])
            pos={k:first[k] for k in ("turn","own_index","block_id","stage","block_length","target_total_moves")}
            duplicate=extract(engine,row,config["visits"],[pos])[0]
            cache_ok=engine.calls==before and duplicate["score_loss"]==first["score_loss"]
        good=[r for r in records if r["status"]=="ok"]
        failed=[r for r in records if r["status"]!="ok"]
        quality={"games":len(rows),"decisions":len(records),"valid_decisions":len(good),
            "elapsed_analysis_seconds":elapsed,"elapsed_total_seconds":time.perf_counter()-start,
            "seconds_per_decision":elapsed/max(len(records),1),
            "cold_seconds_per_decision":max(elapsed,recorded_batch_seconds(records))/max(len(records),1),
            "high_search_seconds_per_decision":max(high_elapsed,stability['recorded_batch_seconds'])/max(len(sample),1),
            "komi_sensitivity_seconds_per_decision":max(sensitivity_elapsed,sensitivity['recorded_batch_seconds'])/max(len(sample),1),
            "failure_fraction":len(failed)/max(len(records),1),"failed_examples":failed[:10],
            "negative_raw_fraction":sum(r["score_loss"]<0 for r in good)/max(len(good),1),
            "same_move_count":sum(r["same_move"] for r in good),
            "same_move_zero_loss":all(r["score_loss"]==0 and r["winrate_loss"]==0 for r in good if r["same_move"]),
            "engine_cache_hits":engine.hits,"engine_uncached_requests":engine.calls,
            "timing_note":"End-to-end batched decision time includes startup/replay and any cache hits; individual request_seconds are queue-to-response latency. Budget adds a 20% margin.",
            "cache_reuse_passed":cache_ok,"stability":stability,"komi_sensitivity":sensitivity,
            "class_colors":dict(collections.Counter(f"{r['rank']}/{r['color']}" for r in rows)),
            "analysis_assumption":"Chinese rules / komi 7.5 when missing. Sensitivity rerun at komi 6.5. Values are model analyses, not original-game true winrates.",
            "stable":stable(stability,config) and cache_ok and len(failed)/max(len(records),1)<=config["max_failure_fraction"]}
        save(out/"smoke_summary.json",quality); print(json.dumps(quality,ensure_ascii=False),flush=True)
        return quality
    finally: engine.close()

def plan(config,smoke):
    # Conservative 20% margin, plus 5% of positions at 4x visits.
    available=config["gpu_budget_hours"]*3600-smoke["elapsed_total_seconds"]
    high_cost=smoke.get("high_search_seconds_per_decision",smoke["seconds_per_decision"]*config["high_visits"]/config["visits"])
    cost=1.2*(smoke.get('cold_seconds_per_decision',smoke['seconds_per_decision'])+config["stability_fraction"]*high_cost)
    chosen=None
    for gc in range(config["max_games_per_player"],0,-1):
        rows=select_games(config,games_cap=gc)
        decisions=sum(len(blocks(parse_sgf(r["sgf"]),r["color"],config["block_length"])) for r in rows)
        if decisions*cost<=available:
            chosen=(rows,gc,config["max_players_per_class"],decisions*cost); break
    if chosen is None:
        for cap in range(config["max_players_per_class"]-5,4,-5):
            rows=select_games(config,players_cap=cap,games_cap=1)
            decisions=sum(len(blocks(parse_sgf(r["sgf"]),r["color"],config["block_length"])) for r in rows)
            if decisions*cost<=available:
                chosen=(rows,1,cap,decisions*cost);break
    if chosen is None: raise RuntimeError("Budget cannot support >=5 players/class with train/validation/test")
    rows,gc,cap,seconds=chosen
    report={"available_seconds":available,"estimated_pilot_seconds":seconds,"games_cap":gc,"players_cap_per_class":cap,
        "games":len(rows),"players":len({r['player_id'] for r in rows}),"seconds_per_decision_with_margin":cost,
        "counts":[{"rank":rank,"split":split,"players":len({r['player_id'] for r in rows if r['rank']==rank and r['split']==split}),
                   "games":sum(r['rank']==rank and r['split']==split for r in rows)} for rank in RANKS for split in ("train","validation","test")]}
    save(Path(config["output_dir"])/"pilot_plan.json",report)
    save(Path(config["output_dir"])/"pilot_selection.json",[{k:v for k,v in r.items() if k!="sgf"} for r in rows])
    return rows,report

def run_pilot(config):
    out=Path(config["output_dir"]); smoke=json.loads((out/"smoke_summary.json").read_text(encoding="utf-8"))
    if (out/"pilot_summary.json").exists():
        return json.loads((out/"pilot_summary.json").read_text(encoding="utf-8"))
    if not smoke["stable"]: raise RuntimeError("Smoke stability/QC gate failed. Increase visits and reduce sample in a NEW output_dir; classification withheld.")
    rows,budget=plan(config,smoke); engine=Engine(config); start=time.perf_counter()
    ledger_path=out/"pilot_budget.json"
    spent_before=json.loads(ledger_path.read_text())["spent_seconds"] if ledger_path.exists() else 0.
    try:
        # Each game file is checkpointed. Overall wall-time stop is checked between games.
        records=[]; elapsed=0.
        for i in range(0,len(rows),10):
            if spent_before+time.perf_counter()-start>budget["available_seconds"]:
                save(out/"pilot_partial.json",records)
                raise RuntimeError("Analysis budget reached; partial extraction saved, no test evaluation")
            part,sec=analyze_games(engine,rows[i:i+10],"pilot_games",config["visits"])
            records.extend(part); elapsed+=sec
            save(ledger_path,{"spent_seconds":spent_before+time.perf_counter()-start})
            save(out/"pilot.json",records)
            print(f"pilot progress {min(i+10,len(rows))}/{len(rows)} games {time.perf_counter()-start:.1f}s",flush=True)
        stability=compare(engine,rows,stability_sample(records,config),config["high_visits"],"pilot_stability",
            deadline=start+budget['available_seconds']-spent_before)
        save(ledger_path,{"spent_seconds":spent_before+time.perf_counter()-start})
        good=[r for r in records if r["status"]=="ok"]
        summary={"games":len(rows),"players":len({r['player_id'] for r in rows}),"decisions":len(records),
            "valid_decisions":len(good),"failure_fraction":1-len(good)/max(len(records),1),
            "negative_raw_fraction":sum(r["score_loss"]<0 for r in good)/max(len(good),1),
            "elapsed_seconds":spent_before+time.perf_counter()-start,"stability":stability,
            "stable":stable(stability,config) and 1-len(good)/max(len(records),1)<=config["max_failure_fraction"]}
        save(out/"pilot_summary.json",summary)
        return summary
    finally: engine.close()

def train(config):
    from .train import train_all
    out=Path(config["output_dir"])
    summary=json.loads((out/"pilot_summary.json").read_text(encoding="utf-8"))
    if not summary["stable"]: raise RuntimeError("Pilot QC gate failed; withholding classification")
    audit_report=json.loads((out/"audit.json").read_text(encoding="utf-8"))
    if audit_report["total_rows"]<100000:
        raise RuntimeError("Sample-sized dataset: no valid formal experiment; smoke only")
    return train_all(config,json.loads((out/"pilot.json").read_text(encoding="utf-8")))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("audit","smoke","pilot","train","all"))
    parser.add_argument("--config",default="experiments/strength/config.json")
    args=parser.parse_args(); config=json.loads(Path(args.config).read_text(encoding="utf-8"))
    out=Path(config["output_dir"]); out.mkdir(parents=True,exist_ok=True)
    if (out/"config.json").exists():
        if json.loads((out/"config.json").read_text())!=config:
            raise RuntimeError("Config changed: use a new output_dir")
    else: save(out/"config.json",config)
    start=time.perf_counter()
    try:
        if args.command in ("audit","all"): audit(config); split_data(config)
        if args.command in ("smoke","all"): run_smoke(config)
        if args.command in ("pilot","all"): run_pilot(config)
        if args.command in ("train","all"): train(config)
        (out/"blocked.json").unlink(missing_ok=True)
    except Exception as e:
        save(out/"blocked.json",{"command":args.command,"error":f"{type(e).__name__}: {e}","elapsed_seconds":time.perf_counter()-start})
        raise
    finally:
        from .report import build
        build(config)

if __name__=="__main__": main()
