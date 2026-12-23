"""One Linux GPU, one sequential XLinear queue. Explicit opt-in, no overwrite."""
import argparse
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.assets import verify_assets, digest
from repro.catalog import RUNS, GROUPS, CONFIG, validate_catalog

OUT = ROOT / 'artifacts/training'
ORDER = list(dict.fromkeys(['T2-01', 'T4-01'] + GROUPS['all']))


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(stamp(), len(ORDER), 'training jobs, first two:', ORDER[:2], flush=True)
    if not args.execute:
        return
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = stamp()
    completed, failed = [], []
    cfg = digest(CONFIG)
    sources = {p.name:digest(p) for p in (ROOT/'repro').glob('*.py')}

    def event(state, job=None, **info):
        msg = dict(time=stamp(), start=start, pid=os.getpid(), state=state, job=job,
                   total=len(ORDER), done=len(completed), failed=failed.copy(), **info)
        line = json.dumps(msg, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with (OUT/'events.jsonl').open('a', encoding='utf8') as f:
            f.write(line+'\n')
        tmp = OUT/'status.tmp'
        tmp.write_text(line+'\n', encoding='utf8')
        tmp.replace(OUT/'status.json')

    key = None
    try:
        event('checking', config_sha256=cfg)
        verify_assets()
        validate_catalog()
        from repro.engine import execute, torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        event('ready', gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
              cuda=torch.version.cuda, workers=0)
        consecutive_errors = 0
        for key in ORDER:
            dest = ROOT/'runs'/key
            job = RUNS[key]
            path = dest/'result.json'
            if dest.exists():
                if not path.exists():
                    raise RuntimeError(f'Archive unfinished run before restarting: {dest}')
                data = json.loads(path.read_text(encoding='utf8'))
                if (data['job'] != job or data['config_sha256'] != cfg or data['source_hashes'] != sources
                        or not (dest/'checkpoint.pth').is_file() or not (dest/'epochs.json').is_file()):
                    raise RuntimeError(f'Inconsistent prior run: {dest}')
                completed.append(key)
                continue
            event('running', key)
            try:
                execute(job, dest, 0)
            except Exception as exc:
                failed.append(key)
                traceback.print_exc()
                event('failed', key, error=str(exc))
                consecutive_errors += 1
                if consecutive_errors >= 2 or 'CUDA error' in str(exc):
                    raise
                continue
            data = json.loads(path.read_text(encoding='utf8'))
            completed.append(key)
            consecutive_errors = 0
            event('saved', key, seconds=data['seconds'], best_epoch=data['best_epoch'],
                  metrics=data['metrics'], checkpoint_sha256=digest(dest/'checkpoint.pth'))
        key = None
        event('reporting')
        from repro.report import report
        report()
        event('incomplete' if failed else 'complete')
        return int(bool(failed))
    except BaseException as exc:
        event('stopped', key, error=str(exc))
        raise


if __name__ == '__main__':
    sys.exit(main())
