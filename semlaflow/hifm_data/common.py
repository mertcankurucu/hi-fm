"""Checked downloads and non-overwriting preparation outputs."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
import zipfile


def file_digest(path, algorithm='sha256'):
    result = hashlib.new(algorithm)
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def download_checked(url, path, checksum, algorithm='sha256', download=False):
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'{path} is missing. Pass --download to fetch the public source.')
        if not url.startswith('https://'):
            raise ValueError('Only HTTPS download URLs are supported')
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.partial', dir=path.parent)
        print('Downloading', url, 'to', temporary, flush=True)
        with os.fdopen(descriptor, 'wb') as handle, urllib.request.urlopen(url, timeout=120) as response:
            shutil.copyfileobj(response, handle, length=8 * 1024 * 1024)
        if file_digest(temporary, algorithm) != checksum:
            raise ValueError(f'Download checksum mismatch; untrusted partial retained at {temporary}')
        # An existing completed cache must never be overwritten by a concurrent invocation.
        try:
            os.link(temporary, path)
        except FileExistsError:
            if file_digest(path, algorithm) != checksum:
                raise ValueError('Concurrent cache file differs')
        Path(temporary).unlink()
    if file_digest(path, algorithm) != checksum:
        raise ValueError(f'Cached source checksum mismatch: {path}. Not replaced or used.')
    return path


def fresh_stage(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists and is preserved: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix='.' + output.name + '.preparing-', dir=output.parent))


def publish(stage, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    Path(stage).rename(output)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def extract_vacuum(archive, output):
    """Extract only vacuum data. Never follow ZIP paths or links outside output."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    with zipfile.ZipFile(archive) as handle:
        selected = []
        for info in handle.infolist():
            parts = PurePosixPath(info.filename).parts
            if (info.filename.startswith('/') or '\\' in info.filename or '..' in parts
                    or any(':' in p for p in parts) or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('Unsafe archive member: ' + info.filename)
            if 'vacuum' not in parts or info.is_dir():
                continue
            relative = Path(*parts[parts.index('vacuum') + 1:])
            if not relative.parts:
                raise ValueError('Malformed vacuum archive member')
            selected.append((info, relative))
        if len({str(p) for _, p in selected}) != len(selected):
            raise ValueError('Duplicate vacuum archive paths')
        if not any(p.name == 'dataset_info.json' for _, p in selected):
            raise ValueError('Archive has no Hugging Face vacuum dataset')
        for info, relative in selected:
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(info) as source, target.open('xb') as destination:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
    return output
