"""Restore ONLY the exact data files previously supplied in sahil.zip.

The corrected code bundle excludes bulky data; this command reconstructs it
from your existing original upload with recorded SHA-256 verification.
"""
from pathlib import Path
import argparse,hashlib,json,zipfile
ROOT=Path(__file__).resolve().parents[1]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path);args=ap.parse_args()
    manifest=json.loads((ROOT/'docs/restored_data_provenance.json').read_text())
    with zipfile.ZipFile(args.archive) as z:
        for row in manifest:
            rel=Path(row['restored_path'])
            if rel.is_absolute() or '..' in rel.parts or rel.parts[0]!='data':raise ValueError('Unsafe manifest path')
            out=ROOT/rel
            if out.exists():
                if digest(out)!=row['sha256']:raise ValueError(f'Existing data differs; refusing to overwrite {rel}')
                print('Verified existing',rel);continue
            out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix(out.suffix+'.restore_tmp')
            if tmp.exists():raise FileExistsError(f'Interrupted restore exists: {tmp}; inspect it first')
            h=hashlib.sha256()
            with z.open(row['zip_member']) as src,tmp.open('xb') as dst:
                for chunk in iter(lambda:src.read(1024*1024),b''):dst.write(chunk);h.update(chunk)
            if h.hexdigest()!=row['sha256']:
                tmp.unlink();raise ValueError('Data checksum mismatch; supplied archive is not the expected source')
            tmp.replace(out);print('Restored and verified',rel)
    print('Matching supplied data restored. No source code, results or checkpoints copied from the older archive.')
if __name__=='__main__':main()
