#!/usr/bin/env python3
"""Validate source identity and syntax without executing historical scripts."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if sys.version_info<(3,11):parser.error('Python 3.11 or newer is required.')
    manifest=json.loads((ROOT/'provenance/SOURCE_MANIFEST.json').read_text())
    errors=[]
    for row in manifest['files']:
        p=ROOT/row['path']
        if not p.is_file() or digest(p)!=row['packaged_sha256']:
            errors.append(dict(kind='source_identity',path=row['path']))
    pyfiles=[]
    for name in ('reference','workflows','scripts'):
        pyfiles.extend((ROOT/name).rglob('*.py'))
    for p in pyfiles:
        try:ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
        except (SyntaxError,UnicodeError) as ex:errors.append(dict(kind='syntax',path=str(p.relative_to(ROOT)),message=str(ex)))
    # Only inspect tracked package areas, not users' own ignored output folders.
    areas=['reference','workflows','protocols','configs','scripts','environments','provenance','docs','validation']
    forbidden={'.svs','.ndpi','.mrxs','.tif','.tiff','.pkl','.pickle','.pt','.pth','.bin','.h5','.hdf5','.parquet','.xlsx','.xls','.pem','.key','.so','.pyc'}
    secrets=[re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
             re.compile(r'(?<![A-Z0-9])AKIA[A-Z0-9]{16}(?![A-Z0-9])'),
             re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),
             re.compile(r'hf_[A-Za-z0-9]{30,}')]
    path_bound=[]
    for area in areas:
        base=ROOT/area
        if not base.exists():continue
        for p in base.rglob('*'):
            if not p.is_file():continue
            rel=str(p.relative_to(ROOT))
            if p.is_symlink():errors.append(dict(kind='symlink',path=rel))
            if p.suffix.lower() in forbidden:errors.append(dict(kind='excluded_payload',path=rel))
            if p.suffix in {'.py','.json','.txt','.md','.tsv','.cpp','.h','.sh','.patch'}:
                content=p.read_text(errors='replace')
                if any(pattern.search(content) for pattern in secrets):
                    errors.append(dict(kind='credential_pattern_needs_review',path=rel))
                if p.suffix in {'.py','.sh'} and re.search(r'/data1?/|/ics/',content):path_bound.append(rel)
    bundle_manifest=ROOT/'provenance/RELEASE_FILES.json'
    if bundle_manifest.exists():
        for row in json.loads(bundle_manifest.read_text())['files']:
            p=ROOT/row['path']
            if not p.is_file() or digest(p)!=row['sha256']:
                errors.append(dict(kind='release_file_identity',path=row['path']))
    report=dict(passed=not errors,source_files=len(manifest['files']),python_files=len(pyfiles),
        source_modifications=[r['path'] for r in manifest['files'] if r['modification']!='none'],
        historical_path_bound_files=len(path_bound),historical_path_note='Expected in preserved research scripts; not promised portable full-cohort launchers.',
        errors=errors,scope='Source and package audit; numerical execution is reported separately. Pattern scanning is not a license or comprehensive privacy audit.')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return 0 if report['passed'] else 1

if __name__=='__main__':
    raise SystemExit(main())
