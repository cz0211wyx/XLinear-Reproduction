"""Frozen MS forward pass. The confirmation data require a separate explicit release."""
import argparse
import json
import csv
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.level_design import PLAN,plan_rows,visible_means,mask_for_origins
from scripts.level_bases import source_job
from repro.model import build,loader,delayed_input
from repro.assets import digest
from repro.catalog import params
from repro.check import windows
from repro.engine import write_json
OUT=ROOT/'runs_level_v2'
DELAYS=PLAN['calibration_delays']


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def split_tensor(row,split):
    job=source_job(row)
    a=params(job)
    assert a.features=='MS' and a.seq_len==96 and a.pred_len==row['H']
    if split=='confirmation':
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        assert row['confirmation_origins'] and job['dataset'] in PLAN['confirmation_datasets']
        start,stop=PLAN['confirmation_label_range_zero_based']
        data=pd.read_csv(Path(a.root_path)/a.data_path)
        assert data.columns[-1]==a.target and len(data)==stop
        vals=data.iloc[:,1:].to_numpy(dtype=np.float64)
        raw=StandardScaler().fit(vals[:8640]).transform(vals[start-96:stop])
    else:
        flag={'calibration':'val','development':'test'}[split]
        dl=loader(job,flag,0)
        ds=dl.dataset
        assert not dl.drop_last and np.array_equal(ds.data_x,ds.data_y)
        raw=ds.data_x
        start=windows(job)[flag+'_label_start']
    series=torch.as_tensor(raw,dtype=torch.float32).contiguous()
    y=series[96:,-1].unfold(0,row['H'],1).contiguous()
    x=series.unfold(0,96,1).transpose(1,2)[:len(y)]
    assert len(x)==row[split+'_origins']==len(y)
    if split!='confirmation':
        for i in (0,len(x)-1):
            assert torch.equal(x[i],torch.as_tensor(ds[i][0]).float())
            assert torch.equal(y[i],torch.as_tensor(ds[i][1]).float()[-a.pred_len:,-1])
    m=mask_for_origins(split,job['dataset'],start,len(y),a.enc_in-1)
    return x,y,m,start


def checkpoint(row):
    key=row['existing_checkpoint']
    if key:
        folder=ROOT/'runs'/key
        log=ROOT/'artifacts/training/events.jsonl'
        expected=next(r['checkpoint_sha256'] for r in map(json.loads,log.read_text(encoding='utf8').splitlines())
                      if r['state']=='saved' and r['job']==key)
        rec=read(folder/'result.json')
    else:
        folder=OUT/'bases'/row['id']
        rec=read(folder/'record.json')
        expected=rec['sha256']
    assert rec['job']==source_job(row)
    path=folder/'checkpoint.pth'
    assert digest(path)==expected
    val=read(folder/'epochs.json')[rec['best_epoch']-1]['val_mse']
    return path,expected,val


@torch.inference_mode()
def cache_one(row,split,device):
    key=row['id']
    dest=OUT/'cache'/split
    dest.mkdir(parents=True,exist_ok=True)
    path,sha,val=checkpoint(row)
    meta=dest/(key+'.json')
    file=dest/(key+'.npz')
    if meta.is_file():
        cached=read(meta)
        assert cached['row']==row and cached['checkpoint']==sha and digest(file)==cached['file_sha256']
        return
    t=time.perf_counter()
    model=build(source_job(row)).eval().requires_grad_(False)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model.to(device)
    x,y,m,start=split_tensor(row,split)
    batch=128
    pred,mu,ages=[],[],[]
    for i in range(0,len(x),batch):
        z=x[i:i+batch].to(device).contiguous()
        mask=m[i:i+batch].to(device)
        pb,mb,ab=[],[],[]
        for d in DELAYS:
            xd,a=delayed_input(z,mask,torch.full((len(z),),d,device=device))
            pb.append(model(xd)[:,:,0])
            mb.append(visible_means(xd,a))
            ab.append(a.to(torch.uint8))
        pred.append(torch.stack(pb,1).cpu())
        mu.append(torch.stack(mb,1).cpu())
        ages.append(torch.stack(ab,1).cpu())
    pred=torch.cat(pred).numpy()
    y=y.numpy()
    mu=torch.cat(mu).numpy()
    ages=torch.cat(ages).numpy()
    mse=np.square(pred[:,0].astype(float)-y).mean()
    if split=='calibration':
        assert np.isclose(val,mse,rtol=2e-4,atol=1e-8),(key,val,mse)
    assert np.isfinite(pred).all() and np.isfinite(mu).all() and np.isfinite(y).all()
    with file.with_suffix('.part').open('wb') as f:
        np.savez(f,pred=pred,y=y,mu=mu,ages=ages,first=start,delays=DELAYS)
    file.with_suffix('.part').replace(file)
    write_json(meta,dict(row=row,checkpoint=sha,split=split,first=start,n=len(y),mse0=mse,
                         file_sha256=digest(file),seconds=time.perf_counter()-t))
    print(split,key,'n',len(y),'clean MSE',round(mse,8),'seconds',round(time.perf_counter()-t,2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--part',choices=['development','new-calibration','confirmation'],default='development')
    p.add_argument('--release-holdout',action='store_true')
    opt=p.parse_args()
    jobs=[]
    for row in plan_rows():
        if opt.part=='development' and row['existing_checkpoint']:
            jobs.extend([(row,'calibration'),(row,'development')])
        if opt.part=='new-calibration' and not row['existing_checkpoint']:
            jobs.append((row,'calibration'))
        if opt.part=='confirmation' and row['confirmation_origins']:
            jobs.append((row,'confirmation'))
    print('Frozen passes',len(jobs),opt.part,flush=True)
    if not opt.execute:
        return
    if opt.part=='confirmation':
        if not opt.release_holdout or not (OUT/'freeze.json').is_file():
            raise RuntimeError('Holdout is locked')
        for rel,expected in read(OUT/'freeze.json')['hashes'].items():
            assert digest(ROOT/rel)==expected,rel
    assert torch.cuda.is_available()
    torch.manual_seed(2025)
    for row,split in jobs:
        cache_one(row,split,torch.device('cuda:0'))


if __name__=='__main__':
    main()
