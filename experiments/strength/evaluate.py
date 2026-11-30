import math
import numpy as np

def competition_scores(y,pred):
    distance=np.abs(np.asarray(y)-np.asarray(pred))
    return np.where(distance==0,1.,np.where(distance==1,math.exp(-1),0.))

def decide(probabilities,mode):
    p=np.asarray(probabilities,dtype=float)
    if mode=="argmax_p": return p.argmax(axis=1)
    if mode!="argmax_U": raise ValueError(mode)
    u=p.copy(); u[:,1:]+=math.exp(-1)*p[:,:-1]; u[:,:-1]+=math.exp(-1)*p[:,1:]
    return u.argmax(axis=1)

def metrics(y,pred):
    y=np.asarray(y); pred=np.asarray(pred); distance=np.abs(y-pred)
    matrix=np.zeros((10,10),dtype=int)
    np.add.at(matrix,(y,pred),1)
    return {"players":len(y),"competition_score":float(competition_scores(y,pred).mean()),
        "accuracy":float((distance==0).mean()),"off_by_one":float((distance==1).mean()),
        "off_by_two_or_more":float((distance>=2).mean()),"confusion_matrix":matrix.tolist()}

def paired_interval(a,b,seed=20261028,reps=2000):
    delta=np.asarray(b)-np.asarray(a); rng=np.random.default_rng(seed)
    estimates=[float(delta[rng.integers(0,len(delta),len(delta))].mean()) for _ in range(reps)]
    return {"mean_difference":float(delta.mean()),"ci95":np.quantile(estimates,[.025,.975]).tolist(),
        "unit":"paired player bootstrap","replicates":reps}
