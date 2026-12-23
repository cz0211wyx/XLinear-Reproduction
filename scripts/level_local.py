"""V3 level calibration from a visible rolling week; no future observation in anchor."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.level_eval import OUT, D, cache, score, report
from scripts.level_bases import source_job
from scripts.level_design import plan_rows
from repro.assets import digest
from repro.catalog import params
from repro.check import windows

CONFIG=ROOT/'configs/level_v3.json'
PLAN3=json.loads(CONFIG.read_text(encoding='utf8'))
DEST=OUT/'local'


def prefix_mean(values,begin,end):
    """Float64 cumulative sums on [0,t). end[B,D,C] always excludes hidden suffixes."""
    if not ((begin>=0).all() and (end<=len(values)).all() and (end>begin).all()):
        raise ValueError('Window indices out of bounds')
    S=np.concatenate([np.zeros((1,values.shape[1])),np.cumsum(values,axis=0,dtype=np.float64)])
    j=np.arange(values.shape[1])
    return (S[end,j]-S[begin,j])/(end-begin)


def local_inputs(raw,t,ages,period):
    # Raw columns are exogenous first; returned columns are target first.
    d=np.concatenate([np.zeros_like(ages[:,:,:1]),ages],axis=-1).astype(np.int64)
    end=t-d
    short=prefix_mean(raw,t-96,end)
    long=prefix_mean(raw,t-period,end)
    # A within-96-step comparison uses the most recent 24 *visible* values per variable.
    recent=prefix_mean(raw,end-24,end)
    return short,short-long,recent-short


def predictors(row,data):
    j=source_job(row)
    a=params(j)
    t0=int(data['first'])
    n=len(data['ages'])
    stop=t0+n-1
    raw=pd.read_csv(Path(a.root_path)/a.data_path,nrows=stop)
    assert raw.columns[-1]==a.target
    values=raw.iloc[:,1:].to_numpy(dtype=np.float64)
    values=StandardScaler().fit(values[:windows(j)['train_stop']]).transform(values)
    values=np.roll(values,1,axis=1)
    t=np.arange(t0,t0+n)[:,None,None]
    period=PLAN3['anchor_days']*PLAN3['samples_per_day'][j['dataset']]
    short,weekly,within=local_inputs(values,t,data['ages'],period)
    assert np.allclose(short,data['mu'],atol=1e-5,rtol=1e-5),row
    return weekly,within


def designs(data,weekly,within,scales):
    week=np.clip(weekly/scales['week_sd'],-3,3)
    recent=np.clip(within/scales['within_sd'],-3,3)
    a=data['ages'].astype(float)/48
    return {'base':week[:,:,:0],'within96':recent,'week_target':week[:,:,:1],
            'week_visible':week, 'week_age':np.concatenate([week,a,a*week[:,:,1:]],-1),
            'week_intercept':np.concatenate([np.ones_like(week[:,:,:1]),week],-1)}


def fit_calibration(row,data,file):
    weekly,within=predictors(row,data)
    coefs={name:np.maximum(np.sqrt(np.mean(arr[:,0]**2,axis=0)),1e-6)
           for name,arr in [('week_sd',weekly),('within_sd',within)]}
    residual=data['y'].mean(axis=-1,dtype=float)[:,None]-data['pred'].mean(axis=-1,dtype=float)
    arms=designs(data,weekly,within,coefs)
    assert list(arms)==PLAN3['arms']
    for arm,X in arms.items():
        k=X.shape[-1]
        if not k:
            coefs[arm]=np.empty(0)
            continue
        w=X.reshape(-1,k)
        coefs[arm]=np.linalg.solve(w.T@w/len(w)+PLAN3['ridge']*np.eye(k),w.T@residual.ravel()/len(w))
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open('xb') as f:
        np.savez(f,**coefs,config=digest(CONFIG))


def run(stage):
    dest=DEST/stage
    if stage=='confirmation':
        freeze=json.loads((OUT/'freeze.json').read_text())
        for rel,value in freeze['hashes'].items():
            assert digest(ROOT/rel)==value
    if stage in ('development','confirmation'):
        dest.mkdir(exist_ok=False,parents=True)
    rows=[]
    for r in plan_rows():
        model=DEST/'models'/(r['id']+'.npz')
        if stage in ('fit','fit-dev'):
            if stage=='fit-dev' and not r['existing_checkpoint']:
                continue
            if not model.is_file():
                fit_calibration(r,cache(r,'calibration'),model)
                print('Fitted',r['id'],flush=True)
            continue
        if not r[stage+'_origins']:
            continue
        data=cache(r,stage)
        with np.load(model,allow_pickle=False) as coef:
            assert coef['config'].item()==digest(CONFIG)
            X=designs(data,*predictors(r,data),coef)
            corrections={k:design@coef[k] for k,design in X.items()}
        rows.extend(score(r,stage,data,corrections,dest))
    if rows:
        report(rows,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit-dev','fit','development','confirmation'])
    p.add_argument('--execute',action='store_true')
    opt=p.parse_args()
    print('V3',opt.stage,'execute' if opt.execute else 'preview only')
    if opt.execute:
        with threadpool_limits(limits=1):
            run(opt.stage)
