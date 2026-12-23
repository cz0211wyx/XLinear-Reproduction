"""Ridge calibration on the original validation segment, paired evaluation on specified data only."""
import argparse
import json
import csv
import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repro.assets import digest
from scripts.level_design import PLAN, plan_rows, feature_width
OUT=ROOT/'runs_level_v2'
D=PLAN['calibration_delays']


def cache(row,split):
    f=OUT/'cache'/split/(row['id']+'.npz')
    info=json.loads(f.with_suffix('.json').read_text(encoding='utf-8'))
    if digest(f)!=info['file_sha256'] or info['row']!=row:
        raise ValueError(f)
    with np.load(f,allow_pickle=False) as z:
        assert z['delays'].tolist()==D and len(z['y'])==row[split+'_origins']
        return {k:z[k] for k in z.files}


def design(data,center,scale):
    z=np.clip((data['mu'].astype(float)-center)/np.maximum(scale,PLAN['sd_floor']),
              -PLAN['clip_z'],PLAN['clip_z'])
    age=data['ages'].astype(float)/PLAN['age_divisor']
    return np.concatenate((np.ones_like(z[:,:,:1]),z,age,age*z[:,:,1:]),axis=-1)


def fit_one(row,path):
    if path.is_file():
        with np.load(path,allow_pickle=False) as params:
            assert params['config'].item()==digest(ROOT/'configs/level_v2.json')
        return
    data=cache(row,'calibration')
    mu=data['mu'][:,0].astype(float)
    center=mu.mean(0)
    scale=mu.std(0)
    X=design(data,center,scale)
    b=data['y'].mean(-1,dtype=float)[:,None]-data['pred'].mean(-1,dtype=float)
    saved=dict(center=center,scale=scale,config=digest(ROOT/'configs/level_v2.json'))
    for arm in PLAN['arms']:
        k=feature_width(arm,mu.shape[1])
        if k:
            w=X[:,:,:k].reshape(-1,k)
            saved[arm]=np.linalg.solve(w.T@w/len(w)+PLAN['ridge_lambda']*np.eye(k),
                                       w.T@b.ravel()/len(w))
        else:
            saved[arm]=np.empty(0)
        assert np.isfinite(saved[arm]).all()
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        np.savez(f,**saved)
    print('Fitted',row['id'],'target coefs',saved['target'].round(6),flush=True)


def score(row,split,data,adjustments,dest):
    # Exact MSE decomposition for constant forecast shifts. Work one delay at a time.
    info=dict(id=row['id'],dataset=row['dataset'],H=row['H'],seed=row['seed'],split=split)
    results=[]
    per_origin=dict(first=data['first'],delays=data['delays'])
    for di,d in enumerate(D):
        residual=data['y'].astype(float)-data['pred'][:,di]
        avg=residual.mean(1)
        shape=np.mean((residual-avg[:,None])**2,axis=1)
        mse0=np.mean(shape+avg**2)
        mae0=np.mean(np.abs(residual))
        per_origin[f'mean_residual_{d}']=avg
        per_origin[f'shape_{d}']=shape
        for arm,shift in adjustments.items():
            b=shift[:,di]
            level=(avg-b)**2
            mse=(shape+level).mean()
            mae=np.abs(residual-b[:,None]).mean()
            per_origin[f'{arm}_shift_{d}']=b
            assert np.isfinite(mse+mae)
            results.append(dict(**info,arm=arm,delay=d,n=len(b),MSE=mse,MAE=mae,
                                shape_mse=shape.mean(),level_mse=level.mean(),base_MSE=mse0,
                                base_MAE=mae0,gain_pct=100*(1-mse/mse0),mae_gain_pct=100*(1-mae/mae0),
                                shift_mean=b.mean(),shift_rms=np.sqrt(np.mean(b*b))))
    with (dest/(row['id']+'.npz')).open('xb') as f:
        np.savez_compressed(f,**per_origin)
    return results


def report(records,dest):
    frame=pd.DataFrame(records)
    frame.to_csv(dest/'scores.csv',index=False)
    cols=['gain_pct','mae_gain_pct']
    by=frame.groupby(['dataset','H','arm','delay'])[cols].mean()
    by.to_csv(dest/'tasks.csv')
    summary=by.groupby(['arm','delay'])[cols].mean()
    summary.to_csv(dest/'summary.csv')
    print('MSE gain percent:')
    print(summary.gain_pct.unstack().round(4).to_string())
    print(by.xs(24,level='delay').gain_pct.unstack().round(4).to_string())


def run_stage(stage):
    dest=OUT/'ridge'/stage
    if stage=='confirmation':
        frozen=json.loads((OUT/'freeze.json').read_text())
        for rel,expected in frozen['hashes'].items():
            assert digest(ROOT/rel)==expected,rel
    if stage not in ('fit','fit-dev'):
        dest.mkdir(exist_ok=False,parents=True)
    records=[]
    for row in plan_rows():
        coef=OUT/'ridge'/'models'/(row['id']+'.npz')
        if stage=='fit-dev' and not row['existing_checkpoint']:
            continue
        if stage in ('fit','fit-dev'):
            fit_one(row,coef)
            continue
        if not row[stage+'_origins']:
            continue
        data=cache(row,stage)
        with np.load(coef,allow_pickle=False) as weights:
            X=design(data,weights['center'],weights['scale'])
            arms={arm:X[:,:,:len(weights[arm])]@weights[arm] for arm in PLAN['arms']}
        records.extend(score(row,stage,data,arms,dest))
    if records:
        report(records,dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','fit-dev','development','confirmation'])
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    print('V2',args.stage,'execute' if args.execute else 'preview only',flush=True)
    if args.execute:
        with threadpool_limits(limits=1):
            run_stage(args.stage)
