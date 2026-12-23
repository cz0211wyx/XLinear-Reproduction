"""Local, read-only audit of level experiments plus tables. Does not access training data."""
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repro.assets import digest

RUN=ROOT/'runs_level_v2'
OUT=ROOT/'artifacts/level_experiments'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate():
    lock=load_json(RUN/'freeze.json')
    for name,sha in lock['hashes'].items():
        assert digest(ROOT/name)==sha,name
    for file in (RUN/'bases').glob('*/record.json'):
        rec=load_json(file)
        assert digest(file.parent/'checkpoint.pth')==rec['sha256']
        epochs=load_json(file.parent/'epochs.json')
        assert max(e['epoch'] for e in epochs if e['saved'])==rec['best_epoch']
        assert (file.parent/'stdout.log').stat().st_size
    assert len(list((RUN/'bases').glob('*/record.json')))==6
    for stage in ('weekly','transfer'):
        assert digest(RUN/stage/'policy.json')==digest(ROOT/'configs'/('level_week_test.json' if stage=='weekly' else 'level_transfer.json'))
        for f in (RUN/stage/'models').glob('*.npz'):
            with np.load(f,allow_pickle=False) as z:
                assert z['checkpoint_sha'].item()==digest(ROOT/'runs'/f.stem/'checkpoint.pth')
    print('Verified frozen files:',len(lock['hashes']))


def check_stage(path,stage,group,njobs,narms,ndelays):
    table=pd.read_csv(path/'scores.csv')
    assert len(table)==njobs*narms*ndelays and table.id.nunique()==njobs
    assert (table.split==stage).all() and table.arm.nunique()==narms
    assert not table.duplicated(['id','delay','arm']).any()
    assert np.isfinite(table.select_dtypes('number')).all().all()
    table['version']=group
    blocks=[]
    for key,subset in table.groupby('id'):
        with np.load(path/(key+'.npz'),allow_pickle=False) as z:
            for d,df in subset.groupby('delay'):
                e=z[f'mean_residual_{d}']
                shape=z[f'shape_{d}']
                baseline=shape+e*e
                for r in df.itertuples():
                    b=z[f'{r.arm}_shift_{d}']
                    score=shape+(e-b)**2
                    assert len(score)==r.n and np.allclose([r.MSE,r.base_MSE],[score.mean(),baseline.mean()],rtol=1e-9)
                    assert np.isclose(100*(1-r.MSE/r.base_MSE),r.gain_pct,atol=1e-8)
                    assert np.isclose(100*(1-r.MAE/r.base_MAE),r.mae_gain_pct,atol=1e-8)
                    ix=r.Index
                    table.loc[ix,'true_mean_residual']=e.mean()
                    table.loc[ix,'alignment_pct']=200*(e*b).mean()/r.base_MSE
                    table.loc[ix,'penalty_pct']=100*(b*b).mean()/r.base_MSE
                    if d!=24 or r.arm=='base':
                        continue
                    size=96+r.H
                    for i in range(max(1,len(e)//size)):
                        part=slice(i*size,None if (i+2)*size>len(e) else (i+1)*size)
                        blocks.append(dict(stage=stage,method=r.arm,id=key,dataset=r.dataset,H=r.H,
                            seed=r.seed,delay=d,start=int(z['first'])+i*size,n=len(e[part]),
                            gain_pct=100*(1-score[part].mean()/baseline[part].mean())))
    return table,blocks


def main():
    validate()
    frames,blocks=[],[]
    groups={'ridge':5,'local':6,'support':6,'blend':2}
    entries=[(RUN/g/stage,stage,g,n,a,4) for g,a in groups.items()
             for stage,n in [('development',18),('confirmation',12)]]
    entries.extend([(RUN/'transfer','transfer','transfer',6,5,4),(RUN/'weekly','weekly','weekly',8,4,2)])
    for entry in entries:
        f,b=check_stage(*entry)
        frames.append(f)
        blocks.extend(b)
    raw=pd.concat(frames,ignore_index=True)
    idx=['split','id','delay']
    assert raw.groupby(idx).base_MSE.nunique().max()==1
    data=raw.drop_duplicates(idx+['arm']).copy()
    base=data[data.delay==0].set_index(['split','id','arm'])
    match=base.reindex(pd.MultiIndex.from_frame(data[['split','id','arm']]))
    data['delay_benefit_pct']=100*((data.base_MSE.to_numpy()-match.base_MSE.to_numpy())
        -(data.MSE.to_numpy()-match.MSE.to_numpy()))/match.base_MSE.to_numpy()
    fields=['split','dataset','H','delay','arm']
    tasks=data.groupby(fields).agg(n_seeds=('id','size'),MSE=('MSE','mean'),MAE=('MAE','mean'),
        base_MSE=('base_MSE','mean'),base_MAE=('base_MAE','mean'),gain_pct=('gain_pct','mean'),
        sd_pct=('gain_pct','std'),mae_gain_pct=('mae_gain_pct','mean'),delay_benefit_pct=('delay_benefit_pct','mean'),
        shift=('shift_mean','mean'),residual=('true_mean_residual','mean'),
        improved_seeds=('gain_pct',lambda v:(v>0).sum())).reset_index()
    tasks['scope']=np.where((tasks.split=='weekly') & (~tasks.H.isin([96,336])),'weekly_extra',tasks.split)
    macro=tasks.groupby(['scope','delay','arm']).agg(tasks=('H','size'),gain_pct=('gain_pct','mean'),
        mae_gain_pct=('mae_gain_pct','mean'),delay_benefit_pct=('delay_benefit_pct','mean'),
        wins=('gain_pct',lambda x:(x>0).sum()),improved_seeds=('improved_seeds','sum'),
        comparisons=('n_seeds','sum')).reset_index()
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,df in [('all_scores',data),('tasks',tasks),('summary',macro),('time_blocks',pd.DataFrame(blocks))]:
        df.to_csv(OUT/(filename+'.csv'),index=False,encoding='utf-8-sig')
    print('Verified',len(raw),'records,',len(data),'after deduplicating baselines')
    print(macro.query("delay==24 and arm in ('week_target','support_zero','age','blend','fixed_quarter','recent_target')").round(5).to_string(index=False))
    print(tasks.query("split=='weekly' and delay==24").pivot(index=['dataset','H'],columns='arm',values='gain_pct').round(3).to_string())


if __name__=='__main__':
    main()
