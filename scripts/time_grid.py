"""Estimate serial GPU time at workers=0 with real training windows. Does not access test windows."""
import argparse
import copy
import csv
import json
import sys
import math
import io
import tempfile
from contextlib import redirect_stdout
from itertools import islice, groupby
from pathlib import Path
from time import perf_counter as now

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.catalog import RUNS, params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--out', type=Path, default=ROOT/'artifacts/timing/grid.jsonl')
    args = p.parse_args()
    if not args.execute:
        print('Preview only. Sample up to 30 batches per unique setting excluding seed.')
        return
    import torch
    import numpy as np
    from torch.utils.data import DataLoader, Subset
    from repro.model import build, loader, augment, labels, INDEPENDENT
    from repro.engine import validation, paired_evaluation, Errors
    device = torch.device('cuda:0')
    torch.manual_seed(2025)
    sync = torch.cuda.synchronize
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/'artifacts/preflight/windows.csv').open(encoding='utf-8-sig') as f:
        counts = {r['id']: r for r in csv.DictReader(f)}
    def bench(job, source, load_s, directory):
        a = params(job)
        base = copy.copy(source)
        base.seq_len, base.pred_len, base.label_len = a.seq_len,a.pred_len,a.label_len
        tr = DataLoader(base,shuffle=True,drop_last=True,batch_size=a.batch_size)
        w = counts[job['id']]
        assert len(tr)*a.batch_size == int(w['train_used'])
        start = now()
        torch.cuda.reset_peak_memory_stats()
        model = build(job).to(device)
        opt = torch.optim.Adam(model.parameters(),lr=a.learning_rate)
        schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.learning_rate, steps_per_epoch=len(tr),
                                         pct_start=a.pct_start,epochs=a.train_epochs)
        sync()
        init_s = now()-start
        model.train()
        rng = torch.Generator().manual_seed(10000+a.random_seed)
        it = iter(tr)
        def train_part(n):
            start = now()
            for _ in range(n):
                b = next(it)
                opt.zero_grad()
                x = b[0].float()
                if job['training']=='delay_aug':
                    x = augment(x,rng)
                y = labels(b,a).to(device)
                loss = torch.nn.functional.mse_loss(model(x.to(device)),y)
                if not math.isfinite(loss.item()):
                    raise RuntimeError(job['id'])
                loss.backward()
                opt.step()
            sync()
            return (now()-start)/n
        if len(tr) < 25:
            raise ValueError(f"{job['id']} requires at least 25 train batches")
        train_part(min(6, len(tr)-24))
        train = [train_part(8) for _ in range(3)]
        validation(model,islice(tr,2),a,device)
        def val_part():
            start = now()
            validation(model,islice(tr,6),a,device)
            sync()
            return (now()-start)/6
        val = [val_part() for _ in range(2)]
        # Proxy final inference and reduction on a few sequential TRAINING windows only.
        subset = Subset(base, range(a.batch_size*6))
        samples = DataLoader(subset, batch_size=a.batch_size, shuffle=False)
        start = now()
        if job['training'] in INDEPENDENT:
            paired_evaluation(job,model,samples,device,directory)
        else:
            acc = Errors()
            with torch.inference_mode():
                for b in samples:
                    acc.update(model(b[0].float().to(device)).cpu(), labels(b,a))
        sync()
        final_s = (now()-start)/len(samples)
        return dict(source_id=job['id'], load_split_s=load_s, init_s=init_s,
                    train_s=train, val_s=val, final_s=final_s,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    cache = {}
    with args.out.open('x',encoding='utf-8') as out, tempfile.TemporaryDirectory() as temp:
        for dataset, jobs in groupby(sorted(RUNS.values(),key=lambda j:j['dataset']), key=lambda j:j['dataset']):
            jobs = list(jobs)
            start = now()
            with redirect_stdout(io.StringIO()):
                source = loader(jobs[0],'train',0).dataset
            load_s = now()-start
            print(dataset,len(jobs),'load',round(load_s,3),flush=True)
            for job in jobs:
                key = (job['training'], job['activation'],
                       tuple(sorted((k,v) for k,v in job['args'].items() if k!='random_seed')))
                if key not in cache:
                    cache[key] = bench(job,source,load_s,Path(temp))
                out.write(json.dumps({'id': job['id'],**cache[key]})+'\n')
                out.flush()
            del source
    print('Done', len(cache), 'unique configs',flush=True)


if __name__=='__main__':
    main()

