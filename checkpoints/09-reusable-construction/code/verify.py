"""Verify release hashes and independently replay the included evidence."""
from pathlib import Path
import hashlib,json,tempfile,zipfile
from audit import audit

ROOT=Path(__file__).resolve().parent.parent

def verify():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text())
    for name,digest in manifest['files_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    with tempfile.TemporaryDirectory() as folder:
        target=Path(folder)
        with zipfile.ZipFile(ROOT/'data/evidence.zip') as z:
            for item in z.namelist():
                path=Path(item)
                assert not path.is_absolute() and '..' not in path.parts,item
            z.extractall(target)
        audit(target/'acquisition',target/'transfer')
    print('Release hashes and independent replay passed.')

if __name__=='__main__':verify()
