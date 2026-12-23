"""Cost pilot. Use temporary models only, no checkpoints or test-set access."""
import argparse
import csv
import json
import platform
import sys
import time
import tempfile
from pathlib import Path
from contextlib import redirect_stdout
import io

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.catalog import RUNS, GROUPS, params
from repro.assets import LOCK


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids', nargs='+', default=GROUPS['pilot'])
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--out', type=Path, default=ROOT/'artifacts/timing/pilot.json')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    jobs = [RUNS[k] for k in args.ids]
    if not args.execute:
        print('Preview only:', args.ids)
        return
    import torch
    import numpy as np
    import random
    from repro.model import build, labels, loader
    from repro.engine import validation, write_json
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    device = torch.device('cuda:0')
    info = dict(python=platform.python_version(), gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__), cuda=torch.version.cuda, commit=LOCK['commit'],
                workers=args.workers, cpu_threads=torch.get_num_threads(), timings=[])
    with (ROOT/'artifacts/preflight/windows.csv').open(encoding='utf-8-sig') as f:
        counts = {r['id']: r for r in csv.DictReader(f)}
    sync = torch.cuda.synchronize
    clock = time.perf_counter
    def timed(job, warm=False):
        a = params(job)
        torch.manual_seed(a.random_seed)
        random.seed(a.random_seed)
        np.random.seed(a.random_seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sync()
        t0 = clock()
        model = build(job).to(device)
        with redirect_stdout(io.StringIO()):
            tr = loader(job,'train',args.workers)
            val = loader(job,'val',args.workers)
        opt = torch.optim.Adam(model.parameters(),lr=a.learning_rate)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.learning_rate,steps_per_epoch=len(tr),
                                                    pct_start=a.pct_start,epochs=a.train_epochs)
        sync()
        t1 = clock()
        model.train()
        for i,batch in enumerate(tr):
            opt.zero_grad()
            x = batch[0].float()
            y = labels(batch,a).to(device)
            loss = torch.nn.functional.mse_loss(model(x.to(device)),y)
            if not np.isfinite(loss.item()):
                raise RuntimeError('Non-finite loss')
            loss.backward()
            opt.step()
            if warm and i==24:
                sync()
                return
        sync()
        t2 = clock()
        validation(model,val,a,device)
        sync()
        t3 = clock()
        # A test-cost proxy uses a second pass over validation, never the real test.
        validation(model,val,a,device)
        sync()
        t4 = clock()
        ntest = int(counts[job['id']]['test_used'])//a.batch_size
        with tempfile.TemporaryDirectory(dir=args.out.parent) as d:
            torch.save(model.state_dict(),Path(d)/'disposable.pth')
            t5 = clock()
        result = dict(id=job['id'], dataset=job['dataset'], task=a.features, L=a.seq_len,
                      H=a.pred_len, batch=a.batch_size, train_batches=len(tr), val_batches=len(val),
                      test_batches=ntest, init_train_val_s=t1-t0, train_s=t2-t1, val_s=t3-t2,
                      proxy_val_s=t4-t3, write_s=t5-t4, train_ms_per_batch=1000*(t2-t1)/len(tr),
                      estimated_epoch_s=t3-t1+(t4-t3)*ntest/len(val)+t5-t4,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print(json.dumps(result),flush=True)
        info['timings'].append(result)
        write_json(args.out,info)
    print('Warmup',flush=True)
    timed(RUNS['T2-01'],True)
    for job in jobs:
        if job['training'] not in ('official','activation_swap','de_proxy'):
            raise ValueError('Use time_grid for independent protocols')
        timed(job)


if __name__=='__main__':
    main()

