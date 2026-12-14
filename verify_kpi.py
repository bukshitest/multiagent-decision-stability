"""Optional diagnostic for complete normalized source matrices, not KPI calibration."""
import argparse, itertools, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent/'section_6_12'))
import sim

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path);p.add_argument('--cycle',required=True)
    p.add_argument('--common-budget',type=float,required=True)
    p.add_argument('--small-budget',type=float);p.add_argument('--minimum-reliable',type=int)
    p.add_argument('--max-combinations',type=int,default=100000)
    a=p.parse_args(); E=a.common_budget; delta=a.small_budget; h=a.minimum_reliable
    if not math.isfinite(E) or not 0<=E<=1:p.error('common budget must be in [0,1]')
    if (delta is None)!=(h is None):p.error('supply both small budget and minimum reliable count')
    if delta is not None and (not math.isfinite(delta) or not 0<=delta<=E):p.error('small budget must be in [0,common budget]')
    if a.max_combinations<1:p.error('positive max-combinations required')
    d=pd.read_csv(a.csv,dtype={c:str for c in ['cycle_id','source_id','alternative_id','criterion_id']})
    ids=['source_id','alternative_id','criterion_id']; cols=['cycle_id',*ids,'normalized_score','criterion_weight']
    if not set(cols)<=set(d):p.error('required columns: '+', '.join(cols))
    d=d[d.cycle_id==a.cycle].copy()
    if d.empty or d[ids].isna().any().any() or d.duplicated(ids).any():p.error('missing cycle or missing/duplicate IDs')
    axes=[sorted(d[c].unique()) for c in ids]; K,n,m=map(len,axes)
    if K<2 or n<2 or m<1:p.error('at least two sources, two alternatives and one criterion required')
    if h is not None and not 1<=h<=K:p.error('minimum reliable count must be within [1,K]')
    idx=pd.MultiIndex.from_product(axes,names=ids)
    d['normalized_score']=pd.to_numeric(d.normalized_score,errors='coerce');d['criterion_weight']=pd.to_numeric(d.criterion_weight,errors='coerce')
    f=d.set_index(ids).normalized_score.reindex(idx).to_numpy().reshape(K,n,m)
    if not np.isfinite(f).all() or np.any((f<0)|(f>1)):p.error('complete scores in [0,1] required; no missing values imputed')
    weights=[]
    for c in axes[2]:
        w=d.loc[d.criterion_id==c,'criterion_weight'].to_numpy()
        if not np.isfinite(w).all() or np.any(w<=0) or not np.allclose(w,w[0],rtol=0,atol=1e-12):p.error('inconsistent criterion weights')
        weights.append(w[0])
    w=np.array(weights)
    if not np.isclose(w.sum(),1,rtol=0,atol=1e-10):p.error('weights must sum to 1')
    fbar=sim.consensus(f);u=1-np.max(w*(fbar.max(0)-fbar),axis=1)
    dom=((fbar[:,None]>=fbar[None,:]).all(2)&(fbar[:,None]>fbar[None,:]).any(2)).any(0)
    candidate=int(sorted(np.flatnonzero(~dom),key=lambda i:(-u[i],-fbar[i]@w,i))[0])
    lo=np.maximum(0,(f-E).max(0)-sim.WIDEN);hi=np.minimum(1,(f+E).min(0)+sim.WIDEN); result={'cycle':a.cycle,'sources':K,'alternatives':n,'criteria':m,'candidate':axes[1][candidate],'common_budget':E,'small_budget':delta,'minimum_reliable':h,'status':'inconsistent','maximum_gap':None,'nonempty_boxes_checked':0,'warning':'Conditional on externally justified budgets and reliability count; not an audit of the true reference.'}
    if np.any(lo>hi):print(json.dumps(result,indent=2));return
    if h is not None and math.comb(K,h)>a.max_combinations:
        result['status']='inconclusive_combination_limit';print(json.dumps(result,indent=2));return
    subsets=[()] if h is None else itertools.combinations(range(K),h)
    best=-np.inf
    for ids_ in subsets:
        l,r=lo,hi
        if ids_:
            l=np.maximum(lo,(f[list(ids_)]-delta-1e-14).max(0));r=np.minimum(hi,(f[list(ids_)]+delta+1e-14).min(0))
        if np.any(l>r):continue
        best=max(best,float(sim.max_gap(l,r,candidate,w)));result['nonempty_boxes_checked']+=1
    if result['nonempty_boxes_checked']:
        result['maximum_gap']=best;result['status']='certified_unique' if best<-1e-11 else 'not_certified'
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
