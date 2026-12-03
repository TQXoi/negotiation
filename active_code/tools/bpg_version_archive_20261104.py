"""Immutable, byte-for-byte version snapshots; restore only into an empty tree."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'checkpoints/bpg_version_archive_20261104'


def freeze(version, sources, metadata):
    if not version or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in version):
        raise ValueError('Use a simple version identifier')
    target = STORE / version
    manifest = dict(version=version, metadata=metadata, sources=sources)
    if (target/'manifest.json').exists():
        assert json.loads((target/'manifest.json').read_text()) == manifest, 'Never overwrite a version; choose a new ID'
    else:
        target.mkdir(parents=True, exist_ok=False)
        for filename, digest in sources.items():
            path = Path(filename).resolve()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, filename
            destination = target/'files'/str(path).lstrip('/')
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        (target/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    for filename, digest in sources.items():
        assert hashlib.sha256((target/'files'/filename.lstrip('/')).read_bytes()).hexdigest() == digest
    return target


def restore(version, destination):
    source = STORE/version
    manifest = json.loads((source/'manifest.json').read_text())
    target = Path(destination).resolve()
    if target.exists():
        raise FileExistsError('Restore requires a new directory; never overwrite the working experiment')
    for filename, digest in manifest['sources'].items():
        assert hashlib.sha256((source/'files'/filename.lstrip('/')).read_bytes()).hexdigest() == digest
    shutil.copytree(source/'files', target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore', required=True)
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    print(restore(args.restore, args.destination))
