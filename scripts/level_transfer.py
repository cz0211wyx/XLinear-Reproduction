"""Supplementary transfer after ETT confirmation; single-seed frozen official models."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repro.catalog import RUNS,params
from repro.model import build,delayed_input,test_masks
from repro.check import windows
from repro.assets import digest
from scripts.level_eval import OUT,PLAN,D,design,score,report
from scripts.level_local import local_inputs

TRANSFER=ROOT/'configs/level_transfer.json'
SPEC=json.loads(TRANSFER.read_text(encoding='utf8'))


def ridge(x,r):
    w=x.reshape(-1,x.shape[-1])
    return np.linalg.solve(w.T@w/len(w)+np.eye(w.shape[1]),w.T@r.ravel()/len(w))


@torch.inference_mode()
def collect(model,raw,start,end,row,split):
    h=row['H']
    n=end-start-h+1
    assert n>0 and start>=672 and end<=len(raw)
    y=np.lib.stride_tricks.sliding_window_view(raw[start:end,-1].astype('float32'),h)
    x=torch.from_numpy(raw[start-96:end].astype('float32')).unfold(0,96,1).transpose(1,2)[:n]
    m=test_masks('transfer/'+split+'/'+row['dataset'],start,n,x.size(-1)-1)
    ages=(m[:,None,:].to(torch.long)*torch.tensor(D)[None,:,None]).numpy()
    t=np.arange(start,start+n)[:,None,None]
    short,long,_=local_inputs(np.roll(raw,1,axis=1),t,ages,SPEC['extra_week_steps'])
    pred=[]
    for i in range(0,n,128):
        z=x[i:i+128].cuda().contiguous()
        mask=m[i:i+128].cuda()
        batch=[]
        for d in D:
            xd,a=delayed_input(z,mask,torch.full((len(z),),d,device=z.device))
            batch.append(model(xd)[:,:,0])
        pred.append(torch.stack(batch,1).cpu())
    result=dict(first=start,delays=D,mu=short,ages=ages,y=y,pred=torch.cat(pred).numpy())
    assert np.isfinite(result['pred']).all() and len(y)==n
    return result,long


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    opt=p.parse_args()
    print('Transfer',SPEC['templates'],digest(TRANSFER),digest(Path(__file__)),flush=True)
    if not opt.execute:
        return
    dest=OUT/'transfer'
    dest.mkdir(parents=True,exist_ok=False)
    weights=dest/'models'
    weights.mkdir()
    (dest/'policy.json').write_bytes(TRANSFER.read_bytes())
    records=[]
    for key in SPEC['templates']:
        job=RUNS[key]
        w=windows(job)
        a=params(job)
        path=ROOT/'runs'/key
        file=Path(a.root_path)/a.data_path
        assert a.random_seed==SPEC['seed'] and a.features=='MS' and a.seq_len==96
        rec=json.loads((path/'result.json').read_text(encoding='utf8'))
        assert rec['job']==job and rec['data_sha256']==digest(file)
        row=dict(id=key,dataset=job['dataset'],H=a.pred_len,seed=a.random_seed)
        print('Loading',row,flush=True)
        frame=pd.read_csv(file)
        cols=[k for k in frame.columns if k not in ('date',a.target)]+[a.target]
        raw=frame[cols].to_numpy(np.float64)
        raw=StandardScaler().fit(raw[:w['train_stop']]).transform(raw)
        assert raw.shape[1]==a.enc_in
        model=build(job).eval().requires_grad_(False)
        model.load_state_dict(torch.load(path/'checkpoint.pth',map_location='cpu',weights_only=True))
        model.cuda()
        cal,weekly=collect(model,raw,w['val_label_start'],w['val_stop'],row,'calibration')
        center=cal['mu'][:,0].mean(0)
        scale=cal['mu'][:,0].std(0)
        z=design(cal,center,scale)
        c=raw.shape[1]
        r=cal['y'].mean(axis=1,dtype=float)[:,None]-cal['pred'].mean(axis=-1,dtype=float)
        v=ridge(z[:,:,:c+1],r)
        u=ridge(z[:,:,:2],r)
        sd=max(np.mean(weekly[:,0,0]**2)**.5,1e-6)
        k=ridge(np.clip(weekly[:,:,:1]/sd,-3,3),r)
        np.savez(weights/(key+'.npz'),center=center,scale=scale,visible=v,target=u,
                 week_scale=sd,week=k,checkpoint_sha=digest(path/'checkpoint.pth'))
        start=w['test_stop'] if a.data.startswith('ETTm') else w['test_label_start']
        if a.data.startswith('ETTm'):
            assert (start,len(raw))==(57600,69680)
        test,week=collect(model,raw,start,len(raw),row,'transfer')
        z=design(test,center,scale)
        trust=1/(1+((test['mu'][:,:,0]-center[0])/max(scale[0],1e-6))**2)
        base=np.zeros_like(trust)
        y=z[:,:,:c+1]@v
        shifts=dict(base=base,visible=y,support_zero=trust*y,support_zero_target=trust*(z[:,:,:2]@u),
                    week_target=np.clip(week[:,:,:1]/sd,-3,3)@k)
        records.extend(score(row,'transfer',test,shifts,dest))
    report(records,dest)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
