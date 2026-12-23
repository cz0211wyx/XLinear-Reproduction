"""Equal-weight average of two supported calibrators; no additional regression."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.level_eval import cache,OUT,score,report,plan_rows
from scripts.level_support import predictions
from repro.assets import digest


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
    dest=OUT/'blend'/a.stage
    dest.mkdir(parents=True,exist_ok=False)
    records=[]
    for row in plan_rows():
        if not row[a.stage+'_origins']:
            continue
        data=cache(row,a.stage)
        with np.load(OUT/'ridge'/'models'/(row['id']+'.npz'),allow_pickle=False) as w:
            arms,_=predictions(data,w)
        shifts={'base':arms['base'],'blend':.5*(arms['support_visible']+arms['support_target'])}
        records.extend(score(row,a.stage,data,shifts,dest))
    report(records,dest)


if __name__=='__main__':
    main()
