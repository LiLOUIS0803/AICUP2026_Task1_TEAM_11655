import importlib.metadata
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
from .data import RANKS,save
from .features import aggregate
from .evaluate import competition_scores,decide,metrics,paired_interval

def player_probabilities(frame,p):
    table=frame[["player_id","rank","split"]].copy()
    table[[f"p{i}" for i in range(10)]]=p
    return table.groupby("player_id",sort=True).agg({"rank":"first","split":"first",**{f"p{i}":"mean" for i in range(10)}}).reset_index()

def train_all(config,records):
    from .qc import ensure_quota
    ensure_quota(config,records)
    training_start=time.perf_counter()
    out=Path(config["output_dir"]); modeldir=out/"models"; modeldir.mkdir(exist_ok=True)
    baseline,acols,bcols=aggregate(records)
    if baseline.empty: raise RuntimeError("No usable extracted games")
    # No model sees identifiers, rank, color, source, or file names as inputs.
    baseline=baseline[baseline.all_valid_n>0].reset_index(drop=True)
    baseline.to_csv(out/"features.csv",index=False)
    save(out/"feature_columns.json",{"A":acols,"B":acols+bcols})
    manifests={}; fitted={}; settings={**config["catboost"],"random_seed":config["seed"],
        "classes_count":10,"allow_writing_files":False,"verbose":False,"task_type":"CPU"}
    variants=[("A",None),("B",None)]+[(f"B-shuffled-{s}",s) for s in config["shuffle_seeds"]]
    for name,seed in variants:
        frame=baseline.copy()
        if seed is not None:
            other,_,_=aggregate(records,seed)
            other=other.set_index("uid").loc[frame.uid]
            frame[bcols]=other[bcols].to_numpy()
        columns=acols if name=="A" else acols+bcols
        tr=frame.split=="train"; va=frame.split=="validation"
        if set(frame.loc[tr,"rank"])!=set(RANKS) or not va.any():
            raise RuntimeError("Ten train classes and a validation set are required")
        counts=frame.loc[tr].groupby("player_id").uid.transform("count")
        weights=1/counts.to_numpy()
        val_counts=frame.loc[va].groupby("player_id").uid.transform("count")
        validation_pool=Pool(frame.loc[va,columns],frame.loc[va,"rank"].map(RANKS.index),weight=1/val_counts.to_numpy())
        model=CatBoostClassifier(**settings)
        fit_start=time.perf_counter()
        model.fit(frame.loc[tr,columns],frame.loc[tr,"rank"].map(RANKS.index),sample_weight=weights,
            eval_set=validation_pool,
            early_stopping_rounds=60,use_best_model=True)
        fit_seconds=time.perf_counter()-fit_start
        model.save_model(str(modeldir/(name+".cbm")))
        # Test predictions deliberately not computed until all validation choices are frozen.
        validation=player_probabilities(frame.loc[va],model.predict_proba(frame.loc[va,columns]))
        p=validation[[f"p{i}" for i in range(10)]].to_numpy(); y=validation["rank"].map(RANKS.index).to_numpy()
        scores={mode:metrics(y,decide(p,mode)) for mode in ("argmax_p","argmax_U")}
        choice=max(scores,key=lambda mode:scores[mode]["competition_score"])
        manifests[name]={"decision":choice,"validation":scores,"best_iteration":model.get_best_iteration(),
            "columns":columns,"shuffle_seed":seed,"fit_seconds":fit_seconds}
        fitted[name]=(model,frame,columns)
        validation.to_csv(out/(name+".validation_probabilities.csv"),index=False)
        print(f"validation {name}: {choice} {scores[choice]['competition_score']:.4f}",flush=True)
    frozen={"settings":settings,"models":manifests,
        "selected_model":max(("A","B"),key=lambda n:manifests[n]["validation"][manifests[n]["decision"]]["competition_score"]),
        "protocol":"Freeze validation choices before computing test predictions; test used once for preregistered comparisons."}
    save(out/"frozen_validation_choices.json",frozen)
    report={"validation":manifests,"test":{},"selected_model":frozen["selected_model"],"rank_order":RANKS,
        "evaluation_unit":"player; arithmetic mean of selected game probabilities; proxy, not official query groups",
        "settings":settings,"package_versions":{p:importlib.metadata.version(p) for p in ("catboost","numpy","pandas","sgfmill")},
        "split_counts":baseline.groupby(["split","rank"]).agg(players=("player_id","nunique"),games=("uid","count")).reset_index().to_dict("records")}
    vectors={}; mode_vectors={"argmax_p":{},"argmax_U":{}}; ids=None
    for name,(model,frame,columns) in fitted.items():
        te=frame.split=="test"; pgame=model.predict_proba(frame.loc[te,columns])
        pergame=frame.loc[te,["uid","player_id","rank","split"]].copy()
        pergame[[f"p{i}" for i in range(10)]]=pgame
        pergame.to_csv(out/(name+".test_game_probabilities.csv"),index=False)
        players=player_probabilities(frame.loc[te],pgame)
        players.to_csv(out/(name+".test_player_probabilities.csv"),index=False)
        if ids is None: ids=players.player_id.tolist()
        assert ids==players.player_id.tolist(),"paired test cohorts differ"
        p=players[[f"p{i}" for i in range(10)]].to_numpy(); y=players["rank"].map(RANKS.index).to_numpy()
        report["test"][name]={mode:metrics(y,decide(p,mode)) for mode in ("argmax_p","argmax_U")}
        chosen=manifests[name]["decision"]; pred=decide(p,chosen)
        vectors[name]=competition_scores(y,pred)
        for mode in mode_vectors: mode_vectors[mode][name]=competition_scores(y,decide(p,mode))
        report["test"][name]["per_class"]={rank:metrics(y[y==i],pred[y==i]) for i,rank in enumerate(RANKS) if (y==i).any()}
        pd.DataFrame(report["test"][name][chosen]["confusion_matrix"],index=RANKS,columns=RANKS).to_csv(out/(name+".confusion.csv"))
    report["paired_B_minus_A"]=paired_interval(vectors["A"],vectors["B"],config["seed"],config["bootstrap_replicates"])
    report["paired_B_minus_A_by_decision"]={mode:paired_interval(v["A"],v["B"],config["seed"],config["bootstrap_replicates"]) for mode,v in mode_vectors.items()}
    shuf=np.array([vectors[f"B-shuffled-{s}"].mean() for s in config["shuffle_seeds"]])
    report["shuffle_score_mean"]=float(shuf.mean()); report["shuffle_score_std"]=float(shuf.std(ddof=1))
    report["paired_B_minus_shuffled_mean"]=paired_interval(np.mean([vectors[f"B-shuffled-{s}"] for s in config["shuffle_seeds"]],axis=0),vectors["B"],config["seed"],config["bootstrap_replicates"])
    # Baselines fixed using train only; helps distinguish signal from class balance.
    prior=baseline[baseline.split=="train"].drop_duplicates("player_id")["rank"].value_counts().reindex(RANKS,fill_value=0).to_numpy(dtype=float)
    prior/=prior.sum(); constant=decide(np.tile(prior,(len(y),1)),"argmax_U")
    report["train_prior_baseline"]=metrics(y,constant)
    report["paired_A_minus_prior"]=paired_interval(competition_scores(y,constant),vectors["A"],config["seed"],config["bootstrap_replicates"])
    report["training_evaluation_elapsed_seconds"]=time.perf_counter()-training_start
    save(out/"evaluation.json",report)
    return report
