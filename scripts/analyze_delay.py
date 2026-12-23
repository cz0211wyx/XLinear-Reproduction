"""Read v1 metrics and optionally probe frozen clean checkpoints on validation only. CPU only."""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.catalog import RUNS, GROUPS, params
from repro.assets import digest

OUT = ROOT/'artifacts/delay_review'


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paired():
    """A/B are matched by dataset, horizon, seed. Each score covers all windows."""
    import pandas as pd
    by = {}
    for key in GROUPS['R']:
        rec = read(ROOT/'runs'/key/'result.json')
        j = rec['job']
        a = params(j)
        assert j == RUNS[key] and a.seq_len == 96 and a.features == 'MS'
        entries = {pair['delay']:pair for pair in rec['pairs']}
        assert len(rec['pairs'])==4 and set(entries)=={0,12,24,48}
        assert entries[0]['on']==entries[0]['off']==rec['metrics']
        assert all(p['mask_version']=='suffix-v1' for p in entries.values())
        index = (j['dataset'], a.pred_len, a.random_seed, j['training'])
        assert index not in by
        by[index] = (key, entries, rec['best_epoch'])
    rows = []
    for (ds,h,seed,method),(aid,a,ae) in sorted(by.items()):
        if method != 'clean':
            continue
        bid,b,be = by[ds,h,seed,'delay_aug']
        for delay in (0,12,24,48):
            windows = a[delay]['off']['windows']
            row = dict(dataset=ds,H=h,seed=seed,delay=delay,clean_id=aid,aug_id=bid,
                       best_clean=ae,best_aug=be,windows=windows)
            for m in ('MSE','MAE'):
                def get(t,d,on=False):
                    r=t[d]['on' if on else 'off']
                    assert r['windows']==windows
                    return r[m]
                x0,xd,xg=get(a,0),get(a,delay),get(a,delay,True)
                y0,yd,yg=get(b,0),get(b,delay),get(b,delay,True)
                assert min(x0,xd,xg,y0,yd,yg)>0
                data = dict(clean0=x0,clean_off=xd,clean_on=xg,aug0=y0,aug_off=yd,aug_on=yg,
                            delay_cost_pct=100*(xd-x0)/x0,aug_cost_pct=100*(yd-y0)/y0,
                            gate_pct=100*(xd-xg)/xd,gate_delta=xd-xg,
                            aug_gate_pct=100*(yd-yg)/yd,aug_pct=100*(xd-yd)/xd,
                            both_pct=100*(xd-yg)/xd,
                            delay_interaction_pct=100*((xd-x0)-(yd-y0))/x0)
                row.update({m+'_'+k:v for k,v in data.items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    assert len(rows)==72 and len(by)==36
    write('paired_effects.csv',rows)
    for index,name in [(['dataset','H','delay'],'by_task.csv'),(['delay'],'macro.csv')]:
        grouped = df.groupby(index,sort=True)
        table = grouped[[k for k in df if k.endswith('_pct')]].mean()
        assert grouped.size().eq(3 if len(index)==3 else 18).all()
        table['gate_positive'] = grouped.MSE_gate_pct.apply(lambda x:int((x>0).sum()))
        table['delay_cost_positive'] = grouped.MSE_delay_cost_pct.apply(lambda x:int((x>0).sum()))
        table['gate_median_pct'] = grouped.MSE_gate_pct.median()
        table['gate_sd_pct'] = grouped.MSE_gate_pct.std()
        table['n'] = grouped.size()
        table.to_csv(OUT/name,encoding='utf-8-sig')
    print('Verified 36 checkpoints / 144 delay pairs. Summary:',OUT,flush=True)


def probe(key, checksum):
    import torch
    from repro.model import build, loader, labels, delayed_input, test_masks, attenuation
    job=RUNS[key]
    a=params(job)
    assert job['training']=='clean' and a.usenorm==1 and a.seq_len==96
    path=ROOT/'runs'/key
    ckpt=path/'checkpoint.pth'
    if digest(ckpt)!=checksum:
        raise RuntimeError(f'Unexpected weights: {key}')
    model=build(job).eval().requires_grad_(False)
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
    val=loader(job,'val',0)
    assert not val.drop_last and isinstance(val.sampler,torch.utils.data.SequentialSampler)
    accum=defaultdict(float)
    def energy(t):
        return t.double().square().sum().item()
    offset=0
    observable=[]
    with torch.inference_mode():
        for b in val:
            x=b[0].float()
            y=labels(b,a).double()
            # Distinct mask namespace from the test experiment. Matched across seeds and H.
            mask=test_masks('val/'+job['dataset'],offset,len(x),a.enc_in-1)
            xd,ages=delayed_input(x,mask,torch.full((len(x),),24))
            fresh=model(x).double()
            def zero_ex(module,inputs,out):
                return torch.cat([torch.zeros_like(out[:,:-1]),out[:,-1:]],1)
            handle=model.backbone.projection.register_forward_hook(zero_ex)
            try:
                no_ex=model(x).double()
            finally:
                handle.remove()
            # At eval time only the last VGM weight enters the forecast.
            gates=[]
            hook=model.backbone.cross.weight.register_forward_hook(
                lambda m,inp,out: gates.append(out[:,:,-1].clone()))
            try:
                off=model(xd).double()
                with attenuation(model,ages,a.seq_len):
                    on=model(xd).double()
            finally:
                hook.remove()
            with attenuation(model,(~mask).long()*24,a.seq_len):
                other=model(xd).double()
            e=y-off
            step=on-off
            accum['fresh']+=energy(y-fresh)
            accum['without']+=energy(y-no_ex)
            accum['delayed']+=energy(e)
            accum['attenuated']+=energy(y-on)
            accum['other']+=energy(y-other)
            accum['delay_move']+=energy(off-fresh)
            accum['no_ex_move']+=energy(no_ex-fresh)
            accum['step']+=energy(step)
            accum['signal']+=2*(e*step).sum().item()
            accum['gate_change']+=energy(gates[0]-gates[1])
            accum['gate_n']+=gates[0].numel()
            accum['level']+=energy(e.mean(dim=1))*a.pred_len
            accum['fresh_level']+=energy((y-fresh).mean(dim=1))*a.pred_len
            # Predefined observable level proxies. No regressor or threshold fitting.
            target=x[:,:,-1].double()
            avg=target.mean(dim=1)
            observable.append(torch.stack([
                e.mean(dim=(1,2)), avg, target[:,-12:].mean(dim=1)-avg,
                off.mean(dim=(1,2))-avg, target.std(dim=1,unbiased=False)
            ],dim=1))
            offset+=len(x)
    v=accum
    assert offset==len(val.dataset)
    assert math.isclose(v['signal']-v['step'],v['delayed']-v['attenuated'],abs_tol=1e-7)
    val_mse=v['fresh']/(offset*a.pred_len)
    best=read(path/'result.json')['best_epoch']
    stored=read(path/'epochs.json')[best-1]['val_mse']
    assert math.isclose(stored,val_mse,rel_tol=2e-4,abs_tol=1e-8),(key,stored,val_mse)
    correlations={}
    data=torch.cat(observable,dim=0)
    # Exclude forecasts straddling the midpoint of the label time axis.
    cut=(offset+a.pred_len-1)//2
    for name,sub in [('early',data[:cut-a.pred_len+1]),('late',data[cut:]),('full',data)]:
        rho=torch.corrcoef(sub.T)[0,1:].tolist()
        for col,number in zip(['mean','recent','forecast_minus_mean','std'],rho):
            correlations[f'r_{name}_{col}']=number
    return dict(id=key,dataset=job['dataset'],H=a.pred_len,seed=a.random_seed,n=offset,
                val_mse=val_mse,saved_val_mse=stored,
                delay_cost_pct=100*(v['delayed']/v['fresh']-1),
                removal_cost_pct=100*(v['without']/v['fresh']-1),
                delay_move_pct=100*math.sqrt(v['delay_move']/v['fresh']),
                removal_move_pct=100*math.sqrt(v['no_ex_move']/v['fresh']),
                gate_gain_pct=100*(1-v['attenuated']/v['delayed']),
                other_gain_pct=100*(1-v['other']/v['delayed']),
                gate_move_pct=100*math.sqrt(v['step']/v['delayed']),
                gate_weight_rms=math.sqrt(v['gate_change']/v['gate_n']),
                alignment_pct=100*v['signal']/v['delayed'],penalty_pct=100*v['step']/v['delayed'],
                level_share_pct=100*v['level']/v['delayed'],
                fresh_level_share_pct=100*v['fresh_level']/v['fresh'],**correlations)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe-val',action='store_true')
    args=p.parse_args()
    paired()
    if args.probe_val:
        import torch
        import pandas as pd
        torch.set_num_threads(3)
        # The local training queue records these digests directly on checkpoint save.
        log = ROOT/'artifacts/training/events.jsonl'
        with log.open(encoding='utf-8') as events:
            sha = {r['job']: r['checkpoint_sha256'] for r in map(json.loads, events)
                   if r['state'] == 'saved'}
        result=[]
        for key in GROUPS['R']:
            if RUNS[key]['training']=='clean':
                result.append(probe(key,sha[key]))
                print('Validated',key,flush=True)
        write('val_probe.csv',result)
        df=pd.DataFrame(result)
        assert len(df)==18
        df.drop(columns=['id','seed']).groupby(['dataset','H']).mean().to_csv(
            OUT/'val_by_task.csv',encoding='utf-8-sig')


if __name__=='__main__':
    main()
