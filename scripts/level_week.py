"""Final additional datasets. Test one learned weekly scalar against matched-history controls."""
import argparse,sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.level_eval import OUT,D,report
from repro.catalog import params,RUNS
from repro.model import build,loader,labels,test_masks,delayed_input
from repro.check import windows
from repro.assets import digest
from torch.utils.data import DataLoader

CONFIG=ROOT/'configs/level_week_test.json'
SPEC=json.loads(CONFIG.read_text())
DEST=OUT/'weekly'


@torch.inference_mode()
def collect(job,model,flag):
    a=params(job)
    ds=loader(job,flag,0).dataset
    batches=DataLoader(ds,batch_size=a.batch_size,shuffle=False,drop_last=False,num_workers=0)
    dates=windows(job)
    start=dates[flag+'_label_start']
    n=len(ds)
    assert n==dates[flag+'_windows'] and a.seq_len==96 and a.features=='MS'
    ex=a.enc_in-1
    m=test_masks('week-test/'+flag+'/'+job['dataset'],start,n,ex)
    # Read the target alone, use original scaler fitted on the training partition.
    target=pd.read_csv(Path(a.root_path)/a.data_path,usecols=[a.target])[a.target].to_numpy(dtype=float)
    target=(target-ds.scaler.mean_[-1])/ds.scaler.scale_[-1]
    s=np.r_[0.,np.cumsum(target)]
    t=start+np.arange(n)
    assert t.min()>=168
    def avg(k):
        return (s[t]-s[t-k])/k
    avg96=avg(96)
    feat=np.column_stack([avg(96)-avg(168),avg(24)-avg(96)])
    delays=D if flag=='val' else [0,24]
    preds=[]
    ys=[]
    i=0
    for b in batches:
        x=b[0].float().cuda()
        y=labels(b,a)[:,:,0]
        assert np.allclose(x[:,:,-1].mean(1).cpu().numpy(),avg96[i:i+len(y)],atol=2e-6)
        mask=m[i:i+len(y)].cuda()
        batch=[]
        for d in delays:
            xd,_=delayed_input(x,mask,torch.full((len(y),),d,device=x.device))
            batch.append(model(xd)[:,:,0])
        preds.append(torch.stack(batch,1).cpu())
        ys.append(y)
        i+=len(y)
    assert i==n
    return feat,torch.cat(ys).numpy(),torch.cat(preds).numpy(),delays,start


def evaluate(key,expected):
    t=time.perf_counter()
    j=RUNS[key]
    a=params(j)
    assert a.random_seed==SPEC['seed']
    p=ROOT/'runs'/key
    assert digest(p/'checkpoint.pth')==expected
    assert digest(Path(a.root_path)/a.data_path)==json.loads((p/'result.json').read_text(encoding='utf8'))['data_sha256']
    model=build(j).requires_grad_(False).eval()
    model.load_state_dict(torch.load(p/'checkpoint.pth',map_location='cpu',weights_only=True))
    model.cuda()
    f,y,pred,ds,_=collect(j,model,'val')
    scale=np.maximum(np.sqrt(np.mean(f**2,axis=0)),1e-6)
    z=np.clip(f/scale,-3,3)
    err=y.mean(-1,dtype=float)[:,None]-pred.mean(-1,dtype=float)
    coef=np.mean(err.mean(1)[:,None]*z,axis=0)/(np.mean(z*z,axis=0)+SPEC['ridge'])
    np.savez(DEST/'models'/(key+'.npz'),coef=coef,scale=scale,checkpoint_sha=expected)
    f,y,pred,delays,start=collect(j,model,'test')
    z=np.clip(f/scale,-3,3)
    moves=dict(base=np.zeros(len(y)),week_target=z[:,0]*coef[0],recent_target=z[:,1]*coef[1],
               fixed_quarter=-.25*z[:,0]*scale[0])
    rows=[]
    store=dict(first=start,delays=delays)
    for idx,d in enumerate(delays):
        e=y.astype(float)-pred[:,idx]
        avg=e.mean(1)
        shape=np.mean((e-avg[:,None])**2,axis=1)
        store[f'mean_residual_{d}']=avg
        store[f'shape_{d}']=shape
        mse0=(e**2).mean()
        mae0=np.abs(e).mean()
        for arm,b in moves.items():
            store[f'{arm}_shift_{d}']=b
            mse=np.mean((e-b[:,None])**2)
            mae=np.abs(e-b[:,None]).mean()
            rows.append(dict(id=key,dataset=j['dataset'],H=a.pred_len,seed=a.random_seed,split='weekly',
                arm=arm,delay=d,n=len(b),MSE=mse,MAE=mae,shape_mse=shape.mean(),
                level_mse=np.mean((avg-b)**2),base_MSE=mse0,base_MAE=mae0,
                gain_pct=100*(1-mse/mse0),mae_gain_pct=100*(1-mae/mae0),
                shift_mean=b.mean(),shift_rms=np.sqrt(np.mean(b*b))))
    np.savez_compressed(DEST/(key+'.npz'),**store)
    print('Saved',key,'weekly slope',coef[0]/scale[0],'seconds',round(time.perf_counter()-t,2),flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    print(SPEC,digest(CONFIG),digest(Path(__file__)),flush=True)
    if not args.execute:
        return
    (DEST/'models').mkdir(exist_ok=False,parents=True)
    (DEST/'policy.json').write_bytes(CONFIG.read_bytes())
    weights={j['job']:j['checkpoint_sha256'] for j in map(json.loads,
        (ROOT/'artifacts/training/events.jsonl').read_text(encoding='utf8').splitlines()) if j['state']=='saved'}
    rows=[]
    for key in SPEC['templates']:
        rows.extend(evaluate(key,weights[key]))
    report(rows,DEST)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
