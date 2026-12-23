"""Seal both the original and development-selected arms before the single holdout release."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from repro.assets import digest
from scripts.level_design import plan_rows
OUT=ROOT/'runs_level_v2'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    policy=json.loads((ROOT/'configs/level_confirmation.json').read_text())
    if not args.execute:
        print(policy)
        return
    if (OUT/'cache'/'confirmation').exists() or any((OUT/k/'confirmation').exists() for k in policy['alternative_versions']):
        raise FileExistsError('Cannot freeze after release')
    files=list((ROOT/'scripts').glob('level_*.py'))+list((ROOT/'configs').glob('level*.json'))
    files+=list((ROOT/'repro').glob('*.py'))+[ROOT/'configs/experiments.json']
    files+=[ROOT/'dataset'/(name+'.csv') for name in policy['holdout']]
    files+=[OUT/name/'development'/'scores.csv' for name in policy['alternative_versions']]
    for r in plan_rows():
        key=r['id']
        for name in ('ridge','local'):
            files.append(OUT/name/'models'/(key+'.npz'))
        files.append(OUT/'cache'/'calibration'/(key+'.json'))
        if r['existing_checkpoint']:
            files.append(ROOT/'runs'/r['existing_checkpoint']/'checkpoint.pth')
        else:
            files.append(OUT/'bases'/key/'checkpoint.pth')
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    with (OUT/'freeze.json').open('x',encoding='utf-8') as f:
        json.dump(dict(time=datetime.now().astimezone().isoformat(),policy=policy,hashes=hashes),f,indent=2)
    print('Locked',len(hashes),'files',digest(OUT/'freeze.json'))


if __name__=='__main__':
    main()
