"""Package the native libraries required by RDKit 2026.9.1 drawing on Vercel Linux."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'backend' / 'drawing_libs'


def unpack(archive):
    # Debian packages contain an ar header followed by a data.tar archive.
    assert archive[:8] == b'!<arch>\n'
    offset = 8
    while offset < len(archive):
        header = archive[offset:offset+60]
        size = int(header[48:58])
        offset += 60
        if header.startswith(b'data.tar'):
            return tarfile.open(fileobj=io.BytesIO(archive[offset:offset+size]), mode='r:*')
        offset += size + (size % 2)
    raise ValueError('Missing data archive')


def main():
    OUT.mkdir(exist_ok=True)
    packages = json.loads(Path(__file__).with_name('drawing_packages.json').read_bytes())
    order = []
    for path, digest in packages:
        raw = urlopen('https://deb.debian.org/debian/' + path, timeout=30).read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch for {path}')
        package = Path(path).name.split('_')[0]
        with unpack(raw) as data:
            libraries = [f for f in data if f.isfile() and '/x86_64-linux-gnu/lib' in f.name and '.so.' in f.name and 'libexpatw' not in f.name]
            library, = libraries
            name = Path(library.name).name
            (OUT / name).write_bytes(data.extractfile(library).read())
            order.append(name)
            notice = next(f for f in data if f.name.endswith('/copyright') and f.isfile())
            (OUT / (package + '.copyright')).write_bytes(data.extractfile(notice).read())
    (OUT / 'order.json').write_text(json.dumps(order))


if __name__ == '__main__':
    main()
