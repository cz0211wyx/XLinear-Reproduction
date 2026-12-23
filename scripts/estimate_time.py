"""Estimate sequential runtime from the pilot and the timing grid. No GPU or model imports."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.catalog import GROUPS, RUNS, params

DEST = ROOT / 'artifacts/timing'


def index(rows):
    data = {}
    for row in rows:
        if row['id'] in data:
            raise ValueError('Duplicate ID ' + row['id'])
        data[row['id']] = row
    if data.keys() != RUNS.keys():
        raise ValueError('Expected exactly the IDs in the training catalog')
    return data


def estimate():
    with (ROOT / 'artifacts/preflight/windows.csv').open(encoding='utf-8-sig') as handle:
        windows = index(row for row in csv.DictReader(handle) if row['id'] in RUNS)
    raw = index(map(json.loads, (DEST/'grid.jsonl').read_text().splitlines()))
    pilot = json.loads((DEST/'pilot.json').read_text(encoding='utf-8'))
    if pilot['workers'] != 0:
        raise ValueError('Grid assumes workers=0')
    observed = {row['id']: row for row in pilot['timings']}
    save = median(row['write_s'] for row in observed.values())
    result = {}
    for key, job in RUNS.items():
        a = params(job)
        row, times = windows[key], raw[key]
        if (row['dataset'], int(row['L']), int(row['H']), int(row['B'])) != (
                job['dataset'], a.seq_len, a.pred_len, a.batch_size):
            raise ValueError(key)
        n, v, t = [math.ceil(int(row[x+'_used']) / a.batch_size) for x in ('train','val','test')]
        independent = job['training'] in ('clean', 'delay_aug')
        train = median(times['train_s']) * n
        val = mean(times['val_s']) * (v if independent else v+t)
        grid_epoch = train + val + save
        # Replace grid estimates with full-epoch pilots where available.
        epoch = observed.get(key, {}).get('estimated_epoch_s', grid_epoch)
        setup = times['init_s'] + (3 if independent else 4) * times['load_split_s']
        final = times['final_s'] * t  # Includes all paired conditions when applicable.
        detail = dict(id=key, dataset=job['dataset'], mode=a.features, L=a.seq_len, H=a.pred_len,
                      B=a.batch_size, source_id=times['source_id'], train_batches=n, val_batches=v,
                      test_batches=t, grid_train_s=train, grid_eval_per_epoch_s=val,
                      grid_epoch_s=grid_epoch, epoch_s=epoch, setup_s=setup, final_s=final,
                      patience=a.patience, sampled_peak_mib=times['peak_allocated_mib'])
        for label, best in [('best5', 5), ('best10', 10), ('cap', a.train_epochs)]:
            count = min(best + a.patience, a.train_epochs)
            detail[label+'_epochs'] = count
            detail[label+'_s'] = setup + epoch*count + final
        result[key] = detail
    return result


def main():
    data = estimate()
    with (DEST/'estimates.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(data.values()))))
        writer.writeheader()
        for row in data.values():
            writer.writerow({k:round(v, 6) if isinstance(v,float) else v for k,v in row.items()})
    print('Unique measurements:',len({r['source_id'] for r in data.values()}))
    print('Subset jobs | hours assuming last improvement at epoch 5, 10, or no early stop')
    for name, keys in GROUPS.items():
        if name == 'profile':
            continue
        print(name, len(keys), *(round(sum(data[k][s+'_s'] for k in keys)/3600,4)
                                 for s in ('best5','best10','cap')))
    print('Grid seconds / full-pilot estimate seconds / relative difference')
    for k in GROUPS['pilot']:
        x, y = data[k]['grid_epoch_s'], data[k]['epoch_s']
        print(k, round(x,3), round(y,3), f'{x/y-1:+.1%}')
    print('Slowest at cap (minutes)')
    for row in sorted(data.values(),key=lambda r:-r['cap_s'])[:10]:
        print(row['id'], row['dataset'], round(row['cap_s']/60,2))


if __name__ == '__main__':
    main()
