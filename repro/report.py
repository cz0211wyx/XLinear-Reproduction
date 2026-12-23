"""Build comparison tables from completed jobs only. No fitting or inference."""
import json
from statistics import mean, stdev
from collections import defaultdict
from pathlib import Path
import numpy as np

from .assets import ROOT
from .catalog import RUNS, PROFILES
from .check import write_csv


def delta(actual, ref):
    return None if actual is None or ref is None else actual-ref


def summarize(results, out):
    rows, paired, speeds, t8 = [], [], [], []
    for record in results:
        job = record['job']
        a = job['args']
        key = dict(id=job['id'], dataset=job['dataset'], task=a['features'], L=a['seq_len'],
                   H=a['pred_len'], model=a['model'], seed=a['random_seed'],
                   activation=job['activation'], protocol=job['training'])
        if 'profile' in record:
            p = record['profile']
            speeds.append(dict(**key, figure=job['figure'], batch=a['batch_size'], gpu=record['gpu'],
                               parameters=record['parameters'], **{k:p[k] for k in
                               ('median_ms','p90_ms','allocated_mib','reserved_mib')}))
            continue
        metrics = record['metrics']
        row = dict(**key, best_epoch=record['best_epoch'], windows=metrics['windows'],
                   hours=record['seconds']/3600, parameters=record['parameters'])
        for k in ('MSE', 'MAE', 'NSE', 'KGE', 'MAPE'):
            measured, ref = metrics.get(k), job['reference'].get(k)
            row.update({k: measured, k+'_paper': ref, k+'_delta': delta(measured, ref)})
        rows.append(row)
        for pair in record.get('pairs', []):
            base = pair['off']['MSE']
            paired.append(dict(**key, delay=pair['delay'], off_MSE=base, on_MSE=pair['on']['MSE'],
                               relative_gain=(base-pair['on']['MSE'])/base if base else None,
                               off_MAE=pair['off']['MAE'], on_MAE=pair['on']['MAE'],
                               windows=pair['off']['windows'], mask=pair['mask_version']))
    for name in sorted({r['dataset'] for r in rows if r['id'].startswith('T4-')}):
        subset = [r for r in rows if r['dataset']==name and r['id'].startswith('T4-')]
        if {r['H'] for r in subset} == {96, 192, 336, 720}:
            t8.append(dict(dataset=name, MSE=mean(r['MSE'] for r in subset), MAE=mean(r['MAE'] for r in subset)))
    primary = defaultdict(list)
    for row in paired:
        if row['protocol']=='clean' and row['delay']==24 and row['relative_gain'] is not None:
            primary[row['dataset'], row['H']].append(row['relative_gain'])
    agg = [dict(dataset=k[0], H=k[1], seeds=len(values), mean_gain=mean(values),
                sd_gain=stdev(values)) for k, values in sorted(primary.items()) if len(values)==3]
    if len(agg)==6:
        agg.append(dict(dataset='macro', H=None, seeds=None,
                        mean_gain=mean(r['mean_gain'] for r in agg), sd_gain=None))
    for filename, entries in [('metrics',rows),('paired',paired),('profiles',speeds),
                              ('table8',t8),('primary',agg)]:
        write_csv(out/(filename+'.csv'), entries)
    return rows, speeds


def figures(rows, speeds, root, out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out/(name+'.png'), dpi=200, bbox_inches='tight')
        plt.close(fig)

    for r in rows:
        code = r['id']
        if code in ('T2-17', 'T4-17', 'T5-04'):
            for sample in (root/code).glob('window_*.npz'):
                with np.load(sample, allow_pickle=False) as x:
                    fig, ax = plt.subplots(figsize=(8, 3))
                    ax.plot(range(-r['L'], 0), x['history'], label='History', color='#466276')
                    ax.plot(x['truth'], label='Observed', color='#168979')
                    ax.plot(x['prediction'], label='XLinear', color='#d66e36')
                    ax.axvline(-.5, linestyle=':', color='#777777')
                    ax.set(title=f"{r['dataset']} {r['task']}  |  {sample.stem}", xlabel='Step',
                           ylabel='Standardized value')
                    ax.legend()
                    save(fig, code+'_'+sample.stem)
        if code == 'F6-01':
            with np.load(root/code/'gates.npz', allow_pickle=False) as gates:
                fig, axes = plt.subplots(1, 2, figsize=(11, 3))
                for ax, name, matrix in zip(axes, ['TGM', 'VGM'], [gates['TGM'], gates['VGM'].T]):
                    graph = ax.imshow(matrix, aspect='auto', vmin=0, vmax=1, cmap='viridis')
                    ax.set(title=name+' / DE proxy', xlabel='Hidden feature')
                    if name=='VGM':
                        ax.set_yticks([0, 1, 2], ['PV + wind', 'Load', 'Global token'])
                    else:
                        ax.set_yticks([])
                    fig.colorbar(graph, ax=ax)
                save(fig, 'fig6_DE_proxy')
    data = [r for r in rows if r['id'].startswith('F7-') or
            (r['id'].startswith('T4-') and r['dataset']=='Weather')]
    if len(data)==24:
        fig, ax = plt.subplots(figsize=(7, 4))
        for h in (96, 192, 336, 720):
            points = sorted((r['L'], r['MSE']) for r in data if r['H']==h)
            ax.plot(*zip(*points), marker='o', label=f'H={h}')
        ax.set(title='Weather / M', xlabel='Lookback', ylabel='MSE')
        ax.legend()
        save(fig, 'fig7_weather')
    perf = sorted([r for r in speeds if r['figure']==8], key=lambda r:r['L'])
    if len(perf)==5 and len({r['gpu'] for r in perf})==1:
        fig, axes = plt.subplots(1,2,figsize=(9,3))
        for ax, k in zip(axes,['allocated_mib','median_ms']):
            ax.plot([r['L'] for r in perf], [r[k] for r in perf], marker='o')
            ax.set(xlabel='Lookback', ylabel=k, title='Weather / M')
        save(fig,'fig8_weather')


def report(root=ROOT/'runs', output=ROOT/'artifacts/reports'):
    results = []
    for key, job in {**RUNS, **PROFILES}.items():
        p = root/key/'result.json'
        if p.is_file():
            record = json.loads(p.read_text(encoding='utf-8'))
            if record['job'] != job:
                raise ValueError(f'Stale config: {key}')
            results.append(record)
    if not results:
        print('No completed results. Nothing to report.')
        return
    from datetime import datetime
    out = output / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    rows, speeds = summarize(results,out)
    figures(rows, speeds, root, out)
    print(f'{len(results)} completed jobs -> {out}')

