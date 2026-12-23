"""Preflight: hash and schema checks, split counts, shape-only CPU inference."""
import csv
import json
import platform
from pathlib import Path
from contextlib import redirect_stdout
import io
import numpy as np
import pandas as pd
from .assets import ROOT, LOCK, verify_assets
from .catalog import RUNS, PROFILES, validate_catalog, params

OUT = ROOT / 'artifacts/preflight'
EXPECTED = {
    'ETTh1': (17420, 7), 'ETTh2': (17420, 7), 'ETTm1': (69680, 7), 'ETTm2': (69680, 7),
    'Weather': (52696, 21), 'Electricity': (26304, 321), 'Traffic': (17544, 862),
    'DO409215': (103827, 7), 'DO425012': (77336, 7), 'Crop': (8914, 8), 'DE': (52416, 3),
    'PEMS03': (26208, 358, 1), 'PEMS04': (16992, 307, 3), 'PEMS07': (28224, 883, 1),
    'PEMS08': (17856, 170, 3)
}


def write_csv(file, entries):
    if not entries:
        return
    with file.open('w', encoding='utf-8-sig', newline='') as out:
        w = csv.DictWriter(out, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)


def inspect_dataset(name, rel):
    path = ROOT / rel
    times = None
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as z:
            raw = z['data']
        shape, data = raw.shape, raw[:, :, 0]
        target = f'node[{data.shape[1]-1}], feature[0]'
    else:
        frame = pd.read_csv(path)
        if frame.columns[0] != 'date' or frame.columns[-1] != ('Price' if name == 'DE' else 'OT'):
            raise ValueError(f'Unexpected columns: {rel}')
        times = pd.to_datetime(frame['date'], errors='raise')
        data = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
        shape, target = data.shape, frame.columns[-1]
    if shape != EXPECTED[name] or not np.isfinite(data).all():
        raise ValueError(f'{rel}: shape {shape} or nonfinite entries')
    row = dict(dataset=name, path=rel, rows=shape[0], channels=shape[1],
               raw_features=shape[2] if len(shape) == 3 else 1, target=target,
               nonfinite=0, first_time=None, last_time=None, step_minutes=None,
               duplicate_times=None, irregular_steps=None, sha256=LOCK['files'][rel]['sha256'])
    if times is not None:
        delta = times.diff().dt.total_seconds().iloc[1:] / 60
        step = delta.mode().iat[0]
        if times.isna().any() or (delta < 0).any():
            raise ValueError(f'Invalid time order: {name}')
        row.update(first_time=str(times.iloc[0]), last_time=str(times.iloc[-1]),
                   step_minutes=step, duplicate_times=int(times.duplicated().sum()),
                   irregular_steps=int((delta != step).sum()))
    return row


def windows(job):
    a = params(job)
    n, c = EXPECTED[job['dataset']][:2]
    if a.enc_in != c:
        raise ValueError(f"Wrong enc_in: {job['id']}")
    if a.data.startswith('ETT'):
        month = 30 * 24 * (4 if a.data.startswith('ETTm') else 1)
        bounds = [0, month * 12, month * 16, month * 20]
    elif a.data == 'PEMS':
        bounds = [0, int(n * .6), int(n * .8), n]
    else:
        bounds = [0, int(n * .7), n - int(n * .2), n]
    record = dict(id=job['id'], dataset=job['dataset'], mode=a.features, L=a.seq_len,
                  H=a.pred_len, B=a.batch_size, model=a.model, activation=job['activation'],
                  training=job['training'], seed=a.random_seed)
    for i, flag in enumerate(('train', 'val', 'test')):
        start = bounds[i] + (a.seq_len if not i or a.data == 'PEMS' else 0)
        available = bounds[i+1] - start - a.pred_len + 1
        drop = not i or job['training'] not in ('clean', 'delay_aug')
        used = (available // a.batch_size) * a.batch_size if drop else available
        if used < 1:
            raise ValueError(f"Empty split: {job['id']}, {flag}")
        record.update({flag+'_label_start': start, flag+'_stop': bounds[i+1],
                       flag+'_windows': available, flag+'_used': used})
    return record


def forward_check(jobs, counts):
    import torch
    from .model import build, loader, labels, attenuation, test_masks, delayed_input
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(2025)
    rows, cache = [], {}
    with torch.inference_mode():
        for job, count in zip(jobs, counts):
            name = job['dataset']
            a = params(job)
            if name not in cache:
                # Compare real loader split lengths once per dataset. No test predictions.
                for flag in ('train', 'val', 'test'):
                    with redirect_stdout(io.StringIO()):
                        batches = loader(job, flag)
                    if len(batches.dataset) != count[flag+'_windows']:
                        raise ValueError(f'Window count mismatch: {name}, {flag}')
                    if flag == 'train':
                        cache[name] = torch.tensor(batches.dataset.data_x[:1536], dtype=torch.float32)
                        sample = batches.dataset[0]
                        target = labels((None, torch.as_tensor(sample[1])[None]), a)
                        ref = cache[name][a.seq_len:a.seq_len+a.pred_len]
                        torch.testing.assert_close(target[0], ref[:, -1:] if a.features == 'MS' else ref)
                    del batches
            x = cache[name][:a.seq_len].unsqueeze(0)
            model = build(job).eval()
            y = model(x)
            expected = (1, a.pred_len, 1 if a.features == 'MS' else a.enc_in)
            if tuple(y.shape) != expected or not torch.isfinite(y).all():
                raise ValueError(job['id'])
            if job['training'] in ('clean', 'delay_aug'):
                mask = test_masks(name, 0, 1, a.enc_in - 1)
                for d in (0, 12, 24, 48):
                    xd, ages = delayed_input(x, mask, torch.tensor([d]))
                    with attenuation(model, ages, a.seq_len):
                        yp = model(xd)
                    if d == 0:
                        torch.testing.assert_close(y, yp, rtol=0, atol=0)
                    if not torch.isfinite(yp).all():
                        raise ValueError('Nonfinite attenuated output')
            rows.append(dict(id=job['id'], input_shape=str(tuple(x.shape)),
                             output_shape=str(tuple(y.shape)), parameters=sum(p.numel() for p in model.parameters()),
                             finite=True, gradients=False))
            del model
    write_csv(OUT / 'forward.csv', rows)
    return torch.__version__


def check(forward=False):
    OUT.mkdir(parents=True, exist_ok=True)
    verify_assets()
    validate_catalog()
    inputs = [inspect_dataset(s['dataset'], rel) for rel, s in LOCK['files'].items() if 'dataset' in s]
    if {row['dataset'] for row in inputs} != set(EXPECTED):
        raise ValueError('Incomplete datasets')
    write_csv(OUT / 'datasets.csv', inputs)
    jobs = [*RUNS.values(), *PROFILES.values()]
    counts = [windows(job) for job in jobs]
    write_csv(OUT / 'windows.csv', counts)
    summary = dict(commit=LOCK['commit'], python=platform.python_version(), numpy=np.__version__,
                   pandas=pd.__version__, datasets=len(inputs), runs=len(RUNS), profiles=len(PROFILES),
                   cpu_forward_shapes=0, optimizer_steps=0, performance_measurements=0)
    if forward:
        summary.update(torch=forward_check(jobs, counts), cpu_forward_shapes=len(jobs))
    payload = json.dumps(summary, indent=2)
    (OUT / 'summary.json').write_text(payload+'\n', encoding='utf-8')
    print(payload)

