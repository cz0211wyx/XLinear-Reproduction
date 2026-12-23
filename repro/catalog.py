"""Map planned jobs to the author's shell commands without executing shell code."""
import argparse
import ast
import copy
import json
import re
import shlex
from functools import lru_cache
from pathlib import Path
from .assets import ROOT, UP, LOCK

CONFIG = ROOT / 'configs/experiments.json'
PLAN = json.loads(CONFIG.read_text(encoding='utf-8'))
RUNS = {e['id']: e for e in PLAN['runs']}
PROFILES = {}
for item in PLAN['profiling']:
    e = copy.deepcopy(RUNS[item['base_id']])
    e.update(id=item['id'], group='profile', training='profile', reference={},
             figure=item['figure'], base_id=item['base_id'])
    e['args'].update({k: item[k] for k in ('seq_len', 'pred_len', 'batch_size')})
    PROFILES[e['id']] = e

GROUPS = {
    'pilot': ['T2-01', 'T4-01', 'T3-09', 'T4-21', 'T5-10'],
    'main': [k for k in RUNS if k[:2] in ('T2', 'T3', 'T4', 'T5')],
    'official': [k for k, e in RUNS.items() if e['training'] == 'official'],
    'paper': [k for k in RUNS if not k.startswith('R-')],
    'all': list(RUNS), 'profile': list(PROFILES)
}
for tag in sorted({k.split('-')[0] for k in RUNS}):
    GROUPS[tag] = [k for k in RUNS if k.startswith(tag + '-')]


def select(group=None, ids=None):
    choices = ids or GROUPS[group or 'pilot']
    if len(set(choices)) != len(choices):
        raise ValueError('Duplicate experiment id')
    combined = {**RUNS, **PROFILES}
    if any(k not in combined for k in choices):
        raise ValueError(f'Unknown id in {choices}')
    return [combined[k] for k in choices]


@lru_cache(maxsize=1)
def defaults():
    result = {}
    tree = ast.parse((UP / 'run_longExp.py').read_text(encoding='utf8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument':
            key = ast.literal_eval(node.args[0]).lstrip('-')
            options = {kw.arg: kw.value for kw in node.keywords}
            result[key] = ast.literal_eval(options['default']) if 'default' in options else False
    return result


def params(job, workers=0):
    cfg = {**defaults(), **job['args']}
    cfg.update(root_path=str(ROOT / cfg['root_path']), num_workers=workers,
               use_gpu=False, use_multi_gpu=False, use_amp=False)
    return argparse.Namespace(**cfg)


@lru_cache(maxsize=None)
def commands(source):
    text = (UP / source).read_text(encoding='utf-8-sig').replace('\\\n', '')
    env = dict(re.findall(r'^(\w+)=([^\s]+)', text, re.M))
    rows = []
    for line in text.splitlines():
        if not line.strip().startswith('python'):
            continue
        words = shlex.split(line, comments=True)
        args = words[words.index('run_longExp.py') + 1:]
        if len(args) % 2 or any(not k.startswith('--') for k in args[::2]):
            raise ValueError(f'Malformed flags in {source}')
        rows.append({k[2:]: env[v[1:]] if v.startswith('$') else v
                     for k, v in zip(args[::2], args[1::2])})
    return rows


def validate_catalog():
    if PLAN['commit'] != LOCK['commit'] or len(RUNS) != len(PLAN['runs']) or len(RUNS) != 229:
        raise ValueError('Unexpected catalog version or duplicate IDs')
    if len(PROFILES) != 10 or len(GROUPS['official']) != 144:
        raise ValueError('Incomplete job set')
    for e in list(RUNS.values()) + list(PROFILES.values()):
        a = e['args']
        path = (Path(a['root_path']) / a['data_path']).as_posix()
        if LOCK['files'][path]['dataset'] != e['dataset']:
            raise ValueError(e['id'])
        if not a.keys() <= defaults().keys() or a['features'] not in ('M', 'MS'):
            raise ValueError(f'Unknown flag or task: {e["id"]}')
        if a['lradj'] != 'type3' or a['itr'] != 1 or a['label_len'] > a['seq_len']:
            raise ValueError(e['id'])
        if e['training'] == 'de_proxy':
            continue
        original = commands(e['source'])[e['command_index'] - 1]
        for k in a.keys() | original.keys():
            if k == 'random_seed' and e['training'] in ('clean', 'delay_aug'):
                continue
            if e['training'] == 'profile' and k in {'seq_len', 'batch_size', 'pred_len'}:
                continue
            expected = type(a[k])(original[k]) if k in original else defaults()[k]
            if a[k] != expected:
                raise ValueError(f"{e['id']}: {k} {a[k]} != {expected}")
    print('OK: configuration sources, explicit flags and inherited defaults')

