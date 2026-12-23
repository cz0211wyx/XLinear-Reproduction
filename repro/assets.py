"""Pinned public inputs. Pure stdlib, usable before installing PyTorch."""
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'upstream/XLinear'
LOCK = json.loads((ROOT / 'configs/assets.json').read_text(encoding='utf-8'))
ARCHIVE = 'upstream/XLinear-8398e65.zip'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path, spec):
    if not path.is_file():
        raise FileNotFoundError(f'{path} missing. Run python -m repro fetch')
    if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
        raise ValueError(f'Unexpected contents: {path}. Move aside manually before re-fetching.')


def unpack(check_only):
    prefix = 'XLinear-' + LOCK['commit'] + '/'
    with zipfile.ZipFile(ROOT / ARCHIVE) as z:
        if z.comment.decode() != LOCK['commit']:
            raise ValueError('Unexpected upstream commit')
        for member in z.infolist():
            if member.is_dir():
                continue
            if not member.filename.startswith(prefix):
                raise ValueError(member.filename)
            dest = UP / member.filename[len(prefix):]
            if not dest.resolve().is_relative_to(UP.resolve()):
                raise ValueError(dest)
            original = z.read(member)
            if not dest.exists() and not check_only:
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open('xb') as f:
                    f.write(original)
            if dest.read_bytes() != original:
                raise ValueError(f'Upstream file differs from archive: {dest}')


def convert_de(dest):
    src = ROOT / 'dataset/DE/DE.original.csv'
    with src.open(encoding='utf-8-sig', newline='') as f, dest.open('w', encoding='utf-8', newline='') as out:
        rows = csv.reader(f)
        cols = next(rows)
        if cols != ['', 'Price', 'Ampirion Load Forecast', 'PV+Wind Forecast']:
            raise ValueError(cols)
        wr = csv.writer(out, lineterminator='\n')
        wr.writerow(['date', cols[3], cols[2], cols[1]])
        for t, price, load, wind in rows:
            wr.writerow([t, wind, load, price])


def fetch_one(dest, spec):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / 'part'
        if 'copy_from' in spec:
            shutil.copyfile(ROOT / spec['copy_from'], stage)
        elif spec.get('transformation') == 'de-column-order-v1':
            convert_de(stage)
        else:
            subprocess.run(['curl', '-fLSs', '--retry', '3', '--connect-timeout', '20',
                            '--max-time', '900', '--output', str(stage), spec['url']], check=True)
        verify(stage, spec)
        if not dest.exists():
            stage.rename(dest)


def verify_assets(fetch=False):
    files = LOCK['files']
    # Extract the repository before materializing the three CSVs it contains.
    for rel in sorted(files, key=lambda x: ('url' not in files[x], x)):
        path, spec = ROOT / rel, files[rel]
        if fetch and not path.exists():
            print('Preparing', rel, flush=True)
            fetch_one(path, spec)
        verify(path, spec)
        if rel == ARCHIVE:
            unpack(check_only=not fetch)
    print(f'OK: {len(files)} file hashes and original code at {LOCK["commit"][:12]}')

