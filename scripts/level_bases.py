"""Fit only the six independent ETTh2 backbones. Never opens the confirmation interval."""
import argparse
import json
import sys
import time
import random
import copy
from contextlib import redirect_stdout
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.level_design import plan_rows
from repro.assets import digest,verify_assets
from repro.catalog import RUNS,validate_catalog


def source_job(row):
    job=copy.deepcopy(RUNS[row['base_template']])
    if not row['existing_checkpoint']:
        job.update(id=row['id'],training='clean',reference={},group='V2-ETTh2')
        job['args']['random_seed']=row['seed']
    return job


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    rows=[r for r in plan_rows() if not r['existing_checkpoint']]
    print('Independent backbone IDs:',[r['id'] for r in rows],flush=True)
    if not args.execute:
        return
    import torch
    import numpy as np
    from repro.model import build
    from repro.engine import fit,write_json
    verify_assets()
    validate_catalog()
    assert torch.cuda.is_available()
    dev=torch.device('cuda:0')
    for row in rows:
        job=source_job(row)
        dest=ROOT/'runs_level_v2'/'bases'/job['id']
        if (dest/'record.json').is_file():
            data=json.loads((dest/'record.json').read_text(encoding='utf8'))
            assert data['job']==job and digest(dest/'checkpoint.pth')==data['sha256']
            continue
        dest.mkdir(exist_ok=False,parents=True)
        seed=row['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print('Starting',job['id'],flush=True)
        start=time.perf_counter()
        model=build(job).to(dev)
        info=dict(job=job,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
                  cuda=torch.version.cuda,workers=0,engine_sha256=digest(ROOT/'repro/engine.py'),
                  data_sha256=digest(ROOT/job['args']['root_path']/job['args']['data_path']))
        write_json(dest/'config.json',info)
        with (dest/'stdout.log').open('x',encoding='utf8',buffering=1) as stream, redirect_stdout(stream):
            best=fit(job,model,dest,0,dev)
        info.update(best_epoch=best,sha256=digest(dest/'checkpoint.pth'),seconds=time.perf_counter()-start)
        write_json(dest/'record.json',info)
        print('Saved',job['id'],best,round(info['seconds'],1),flush=True)


if __name__=='__main__':
    main()
