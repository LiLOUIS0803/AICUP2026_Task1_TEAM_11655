import hashlib
import numpy as np
import pandas as pd

def stats(values):
    x=np.asarray(values,dtype=float)
    if len(x)==0:
        return {k:float("nan") for k in ("mean","median","std","p75","p90","gt1","gt3","gt5")}
    return {"mean":float(x.mean()),"median":float(np.median(x)),"std":float(x.std()),
        "p75":float(np.quantile(x,.75)),"p90":float(np.quantile(x,.9)),
        "gt1":float((x>1).mean()),"gt3":float((x>3).mean()),"gt5":float((x>5).mean())}

def longest(sequence,predicate):
    best=run=0
    for value in sequence:
        run=run+1 if value is not None and predicate(value) else 0
        best=max(best,run)
    return best

def temporal(block_records):
    """Input includes missing positions; missing values break every sequence."""
    seq=[r.get("score_loss_clipped") if r["status"]=="ok" else None for r in block_records]
    rolling=[]; after=[]; events=[]
    for i,x in enumerate(seq):
        if i>=4 and all(v is not None for v in seq[i-4:i+1]): rolling.append(float(np.mean(seq[i-4:i+1])))
        if x is not None and x>3:
            following_values=[]
            for following in seq[i+1:i+4]:
                if following is None: break
                after.append(following)
                following_values.append(following)
            if following_values: events.append(float(np.mean(following_values)))
    return {"good_longest":longest(seq,lambda x:x<=1),"bad_longest":longest(seq,lambda x:x>3),
        "rolling5_mean":float(np.mean(rolling)) if rolling else float("nan"),
        "rolling5_std":float(np.std(rolling)) if rolling else float("nan"),
        "rolling5_max":max(rolling) if rolling else float("nan"),"rolling5_n":len(rolling),
        "after_blunder_mean":float(np.mean(after)) if after else float("nan"),"after_blunder_n":len(after),
        "after_blunder_event_mean":float(np.mean(events)) if events else float("nan"),"after_blunder_events":len(events)}

def shuffled(block_records,seed,uid,block_id):
    # Permute paired (score, winrate) observations only; preserve missing slots.
    result=[dict(r) for r in block_records]
    valid=[i for i,r in enumerate(result) if r["status"]=="ok"]
    rng=np.random.default_rng(int(hashlib.sha256(f"{seed}:{uid}:{block_id}".encode()).hexdigest()[:16],16))
    order=rng.permutation(valid)
    keys=("score_loss","winrate_loss","score_loss_clipped","winrate_loss_clipped")
    for dst,src in zip(valid,order):
        for k in keys: result[dst][k]=block_records[int(src)][k]
    return result

def aggregate(records,shuffle_seed=None):
    grouped={}
    for r in records: grouped.setdefault(r["uid"],[]).append(r)
    rows=[]; a_columns=None
    for uid,items in grouped.items():
        items=sorted(items,key=lambda r:r["turn"]); first=items[0]
        features={}
        for stage in ("all","early","middle","late"):
            subset=items if stage=="all" else [r for r in items if r["stage"]==stage]
            valid=[r for r in subset if r["status"]=="ok"]
            features[f"{stage}_valid_n"]=len(valid)
            features[f"{stage}_sampled_n"]=len(subset)
            features[f"{stage}_missing_fraction"]=1-len(valid)/len(subset) if subset else 1.
            for variant in ("score_loss","score_loss_clipped"):
                for name,value in stats([r[variant] for r in valid]).items(): features[f"{stage}_{variant}_{name}"]=value
            for variant in ("winrate_loss","winrate_loss_clipped"):
                values=[r[variant] for r in valid]
                features[f"{stage}_{variant}_mean"]=float(np.mean(values)) if values else np.nan
                features[f"{stage}_{variant}_p90"]=float(np.quantile(values,.9)) if values else np.nan
        if a_columns is None: a_columns=list(features)
        block_stats=[]
        for block_id,stage in enumerate(("early","middle","late")):
            subset=[r for r in items if r["block_id"]==block_id]
            if shuffle_seed is not None: subset=shuffled(subset,shuffle_seed,uid,block_id)
            summary=temporal(subset);block_stats.append(summary)
            for name,value in summary.items(): features[f"seq_{stage}_{name}"]=value
        # Pool valid within-block windows, NEVER concatenate blocks to create windows.
        features['seq_all_good_longest']=max(s['good_longest'] for s in block_stats)
        features['seq_all_bad_longest']=max(s['bad_longest'] for s in block_stats)
        rolling=[s for s in block_stats if s['rolling5_n']]
        n=sum(s['rolling5_n'] for s in rolling)
        mean=sum(s['rolling5_n']*s['rolling5_mean'] for s in rolling)/n if n else np.nan
        variance=sum(s['rolling5_n']*(s['rolling5_std']**2+s['rolling5_mean']**2) for s in rolling)/n-mean**2 if n else np.nan
        features.update(seq_all_rolling5_n=n,seq_all_rolling5_mean=mean,
            seq_all_rolling5_std=float(np.sqrt(max(variance,0))) if n else np.nan,
            seq_all_rolling5_max=max(s['rolling5_max'] for s in rolling) if n else np.nan)
        for name,count in (('after_blunder_mean','after_blunder_n'),('after_blunder_event_mean','after_blunder_events')):
            valid=[s for s in block_stats if s[count]];total=sum(s[count] for s in valid)
            features['seq_all_'+count]=total
            features['seq_all_'+name]=sum(s[count]*s[name] for s in valid)/total if total else np.nan
        rows.append({"uid":uid,"player_id":first["player_id"],"rank":first["rank"],"split":first["split"],**features})
    frame=pd.DataFrame(rows)
    return frame,a_columns or [],[c for c in frame if c.startswith("seq_")]

def verify_smoke_features(config):
    import json
    from pathlib import Path
    from .data import save
    out=Path(config['output_dir'])
    records=json.loads((out/'smoke.json').read_text(encoding='utf-8'))
    valid=[r for r in records if r['status']=='ok']
    assert valid
    assert all(r['pre_root']['currentPlayer']==r['color'] for r in valid)
    assert all(r[role+'_root']['currentPlayer']!=r['color'] for r in valid for role in ('best','actual'))
    frame,a,b=aggregate(records)
    assert not set(a+b)&{'rank','player_id','game_id','uid','color','split'}
    assert (frame['all_score_loss_clipped_mean'].dropna()>=0).all()
    assert (frame['seq_all_good_longest']<=config['block_length']).all()
    assert (frame['seq_all_bad_longest']<=config['block_length']).all()
    for seed in config['shuffle_seeds']:
        other,_,_=aggregate(records,seed)
        np.testing.assert_allclose(frame[a],other[a],equal_nan=True,rtol=0,atol=0)
    frame.to_csv(out/'smoke_features.csv',index=False)
    result={'games':len(frame),'decisions':len(records),'A_features':len(a),'B_features':len(a+b),
            'identifier_features':False,'A_unchanged_for_all_shuffle_seeds':True,
            'within_block_streak_bounds_passed':True,
            'pre_mover_matches_target_color':True,'post_branch_turn_switches_correctly':True,
            'note':'Real smoke feature verification only; no classification score estimated from these 20 games.'}
    save(out/'smoke_feature_summary.json',result)
    return result
