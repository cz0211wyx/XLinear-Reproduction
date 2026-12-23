"""Safe by default. 'run' and 'profile' only display jobs without --execute."""
import argparse
import json
import os

from .catalog import GROUPS, select, validate_catalog
from .assets import ROOT, verify_assets


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='plan',
                        choices=('fetch', 'verify', 'check', 'plan', 'run', 'profile', 'report'))
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--group', choices=list(GROUPS))
    group.add_argument('--ids', nargs='+')
    parser.add_argument('--forward', action='store_true', help='CPU eval only for check')
    parser.add_argument('--execute', action='store_true', help='explicitly allow GPU updates for run/profile')
    parser.add_argument('--workers', type=int, default=0, help='DataLoader workers, 0 for portable single-process loading')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0, help='0-based shard')
    parser.add_argument('--skip-completed', action='store_true')
    cfg = parser.parse_args(argv)
    if cfg.execute and cfg.action not in ('run', 'profile'):
        parser.error('--execute only applies to run or profile')
    if cfg.forward and cfg.action != 'check':
        parser.error('--forward belongs to check')
    if not 0 <= cfg.shard < cfg.shards or cfg.workers < 0:
        parser.error('Invalid shard or worker count')
    if cfg.action == 'fetch':
        return verify_assets(fetch=True)
    if cfg.action == 'verify':
        verify_assets()
        return validate_catalog()
    if cfg.action == 'check':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from .check import check
        return check(cfg.forward)
    if cfg.action == 'report':
        from .report import report
        return report()
    if cfg.execute and cfg.action == 'run' and not (cfg.ids or cfg.group):
        parser.error('Specify --group or --ids before executing training')
    try:
        jobs = select(cfg.group or ('profile' if cfg.action == 'profile' else None), cfg.ids)
    except ValueError as exc:
        parser.error(str(exc))
    if cfg.action != 'plan' and any((j['training'] == 'profile') != (cfg.action == 'profile') for j in jobs):
        parser.error('Separate training and profiling jobs')
    jobs = jobs[cfg.shard::cfg.shards]
    if not jobs:
        parser.error('Empty selection')
    print(f"{'EXECUTE' if cfg.execute else 'PREVIEW'}: {len(jobs)} job(s)")
    for job in jobs:
        a = job['args']
        print(job['id'], job['dataset'], a['features'], a['seq_len'], a['pred_len'],
              a['model'], job['activation'], job['training'], f"seed={a['random_seed']}")
    if not cfg.execute:
        return
    verify_assets()
    validate_catalog()
    from .engine import execute
    for job in jobs:
        dest = ROOT / 'runs' / job['id']
        if cfg.skip_completed and (dest/'result.json').exists():
            result = json.loads((dest/'result.json').read_text(encoding='utf8'))
            if result['job'] != job:
                raise ValueError(f'Job definition changed: {dest}')
            print('Already completed', job['id'])
            continue
        if dest.exists():
            raise FileExistsError(f'Refusing to overwrite {dest}. Archive this directory before retrying.')
        execute(job, dest, cfg.workers)


if __name__ == '__main__':
    cli()

