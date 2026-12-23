"""V4: attenuate extrapolation of the level calibration. No new data or fitted parameters."""
import argparse,json
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.level_eval import cache,OUT,PLAN,plan_rows,design,score,report
from repro.assets import digest


def predictions(data,w):
    X=design(data,w['center'],w['scale'])
    adj={name:X[:,:,:len(w[name])]@w[name] for name in PLAN['arms']}
    z=(data['mu'][:,:,0].astype(float)-w['center'][0])/max(w['scale'][0],PLAN['sd_floor'])
    trust=1/(1+z*z)
    out={'base':adj['base']}
    for arm in ('target','visible','age'):
        out['support_'+arm]=adj['offset']+trust*(adj[arm]-adj['offset'])
    out['support_zero']=trust*adj['visible']
    out['half_visible']=.5*adj['visible']
    return out,trust


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['development','confirmation'])
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not a.execute:
        print('Preview',a.stage)
        return
    if a.stage=='confirmation':
        for rel,value in json.loads((OUT/'freeze.json').read_text())['hashes'].items():
            assert digest(ROOT/rel)==value
    dest=OUT/'support'/a.stage
    dest.mkdir(parents=True,exist_ok=False)
    records=[]
    for row in plan_rows():
        if not row[a.stage+'_origins']:
            continue
        data=cache(row,a.stage)
        with np.load(OUT/'ridge'/'models'/(row['id']+'.npz'),allow_pickle=False) as w:
            corrections,trust=predictions(data,w)
        print(row['id'],'mean trust',round(trust.mean(),4),flush=True)
        records.extend(score(row,a.stage,data,corrections,dest))
    report(records,dest)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
