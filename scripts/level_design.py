"""V2 forward design and schedule preview only. No fitting, no test reader, no optimizer."""
import csv
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repro.catalog import RUNS, GROUPS, params

PLAN=json.loads((ROOT/'configs/level_v2.json').read_text(encoding='utf-8'))


def feature_width(arm, channels):
    ex=channels-1
    return dict(base=0, offset=1, target=2, visible=2+ex, age=2+3*ex)[arm]


def mask_for_origins(split, dataset, first, n, ex):
    """Use disjoint namespace for each split and the same origins across arms and H."""
    from repro.model import test_masks
    if split not in ('calibration','development','confirmation') or first<0 or ex%2:
        raise ValueError('V2 expects an absolute origin, a known split and an even exogenous count')
    name=PLAN['mask_namespace'].format(split=split,dataset=dataset)
    return test_masks(name,first,n,ex)


def visible_means(x,ages):
    """x: [B,96,C], ages: [B,C-1] integer unavailable suffix lengths. Last channel is target."""
    import torch
    if x.ndim!=3 or x.size(1)!=PLAN['lookback'] or not x.is_floating_point():
        raise ValueError('Require floating-point history [B,96,C]')
    batch,length,channels=x.shape
    if ages.shape!=(batch,channels-1) or ages.dtype not in (torch.long,torch.int32):
        raise ValueError('Invalid exogenous ages')
    if ages.device!=x.device or (ages<0).any() or (ages>=length).any():
        raise ValueError('Require at least one real observation per channel')
    count=length-ages
    keep=torch.arange(length,device=x.device)[None,:,None]<count[:,None,:]
    ex=torch.where(keep,x[:,:,:-1],0.).sum(dim=1)/count
    return torch.cat((x[:,:,-1].mean(dim=1,keepdim=True),ex),dim=1)


def features(x,ages,center,scale,arm='age'):
    """Calibration center and scale are supplied, never estimated here. Target first."""
    import torch
    means=visible_means(x,ages)
    if center.shape!=(x.size(-1),) or scale.shape!=center.shape or (scale<0).any():
        raise ValueError('Expected target-first calibration vectors of length C')
    z=((means-center)/scale.clamp_min(PLAN['sd_floor'])).clamp(-PLAN['clip_z'],PLAN['clip_z'])
    a=ages.to(x)/PLAN['age_divisor']
    all_terms=torch.cat((torch.ones_like(z[:,:1]),z,a,a*z[:,1:]),dim=1)
    return all_terms[:,:feature_width(arm,x.size(-1))]


def correct(base,design,coefficients):
    """Post-denormalization correction in dataset-standardized units. One scalar per window."""
    if (base.ndim!=3 or base.size(-1)!=1 or design.ndim!=2 or design.size(0)!=base.size(0)
            or coefficients.shape!=(design.size(1),)):
        raise ValueError('Invalid MS forecast, features or coefficients')
    if not design.size(1):
        return base
    return base+(design@coefficients)[:,None,None]


def plan_rows():
    """Each row is a backbone, not an optimizer run. Do not consult any test labels."""
    from repro.check import windows
    pool={(RUNS[k]['dataset'],RUNS[k]['args']['pred_len'],RUNS[k]['args']['random_seed']):k
          for k in GROUPS['R'] if RUNS[k]['training']=='clean'}
    rows=[]
    for ds in dict.fromkeys(PLAN['development_datasets']+PLAN['confirmation_datasets']):
        for h in PLAN['horizons']:
            for seed in PLAN['seeds']:
                key=pool.get((ds,h,seed))
                ref=key or PLAN['new_backbone_templates'][ds][str(h)]
                a=params(RUNS[ref])
                assert (RUNS[ref]['dataset'],a.pred_len,a.seq_len,a.features)==(ds,h,96,'MS')
                w=windows(RUNS[ref])
                confirm=ds in PLAN['confirmation_datasets']
                start,stop=PLAN['confirmation_label_range_zero_based']
                if confirm:
                    assert start==w['test_stop'] and start>w['val_stop']
                rows.append(dict(id=f'V2-{len(rows)+1:02d}',dataset=ds,H=h,seed=seed,
                            existing_checkpoint=key or '',base_template=ref,
                            next_action='reuse_frozen' if key else 'future_clean_training_only',
                            calibration_start=w['val_label_start'],calibration_stop=w['val_stop'],
                            calibration_origins=w['val_windows'],
                            development_origins=w['test_windows'] if ds in PLAN['development_datasets'] else 0,
                            confirmation_origins=stop-start-h+1 if confirm else 0,
                            age_coefficients=feature_width('age',a.enc_in)))
    return rows


def main():
    rows=plan_rows()
    dest=ROOT/'artifacts/delay_review/plan_v2.csv'
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Design only. Reusable:',sum(bool(r['existing_checkpoint']) for r in rows),
          'Future bases:',sum(not r['existing_checkpoint'] for r in rows))
    print(dest)


if __name__=='__main__':
    main()
