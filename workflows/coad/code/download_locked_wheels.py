#!/usr/bin/env python3
"""Resumable exact-range downloads from the already frozen uv registry lock.

Only official lock URLs are accepted. Every assembled wheel must match SHA256.
No package code is imported or executed by this downloader.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import tomllib
import urllib.request
import urllib.parse
from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

WORK=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--names',required=True);ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--receipt-name',default='DOWNLOAD_RECEIPT.json')
    args=ap.parse_args()
    if not 1<=args.workers<=16:raise ValueError('Download concurrency ceiling 16')
    if Path(args.receipt_name).name!=args.receipt_name or not args.receipt_name.endswith('.json'):
        raise ValueError('Receipt must be a JSON basename inside the wheelhouse')
    names=set(args.names.split(','));data=tomllib.loads((WORK/'env/local_training/uv.lock').read_text())
    wh=WORK/'env/locked_wheelhouse';wh.mkdir(exist_ok=True);parts=wh/'parts';parts.mkdir(exist_ok=True)
    chosen=[];jobs=[];compatible_tags=set(sys_tags())
    for package in data['package']:
        if package['name'] not in names:continue
        matches=[w for w in package.get('wheels',[]) if parse_wheel_filename(
            urllib.parse.unquote(urllib.parse.urlparse(w['url']).path.rsplit('/',1)[-1]))[3] & compatible_tags]
        if len(matches)!=1:raise ValueError((package['name'],'ambiguous wheel selection',len(matches)))
        w=dict(matches[0]);url=w['url'];host=urllib.parse.urlparse(url).hostname
        if host not in {'files.pythonhosted.org','download-r2.pytorch.org','download.pytorch.org'}:raise ValueError('Nonofficial frozen wheel URL')
        if 'size' not in w:
            req=urllib.request.Request(url,headers={'Range':'bytes=0-0','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=60) as response:
                cr=response.headers.get('Content-Range','')
                if response.status!=206 or not cr.startswith('bytes 0-0/'):raise ValueError('Cannot verify remote wheel byte length')
                w['size']=int(cr.rsplit('/',1)[1])
        w['name']=package['name'];w['path']=str(wh/urllib.parse.unquote(url.rsplit('/',1)[-1]));chosen.append(w)
        final=Path(w['path']);expected=w['hash'].removeprefix('sha256:')
        if final.exists() and final.stat().st_size==w['size'] and digest(final)==expected:
            print(json.dumps(dict(event='wheel_reused',name=w['name'])),flush=True);continue
        prefix=parts/expected;prefix.mkdir(exist_ok=True)
        for start in range(0,w['size'],1024**2):
            stop=min(start+1024**2,w['size']);jobs.append((w,prefix,start,stop))
    if {w['name'] for w in chosen}!=names:raise ValueError('Package absent from frozen lock')
    done=0;started=time.monotonic()
    def get(job):
        w,prefix,start,stop=job;path=prefix/f'{start:012d}_{stop:012d}.part'
        if path.exists() and path.stat().st_size==stop-start:return stop-start
        for attempt in range(4):
            try:
                req=urllib.request.Request(w['url'],headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(req,timeout=60) as response:
                    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{stop-1}/{w["size"]}':
                        raise ValueError('HTTP server did not honor exact locked range')
                    tmp=path.with_suffix('.pending');received=0
                    with tmp.open('wb') as f:
                        while True:
                            b=response.read(65536)
                            if not b:break
                            received+=len(b)
                            if received>stop-start:raise ValueError('Range response overflow')
                            f.write(b)
                        f.flush();os.fsync(f.fileno())
                    if received!=stop-start:raise ValueError('Truncated range')
                    os.replace(tmp,path)
                return stop-start
            except Exception:
                if attempt==3:raise
                time.sleep(2*(attempt+1))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(get,j) for j in jobs]
        for future in as_completed(futures):
            done+=future.result()
            if done//(8*1024**2)!=(done-future.result())//(8*1024**2):
                print(json.dumps(dict(event='range_progress',bytes_completed=done,bytes_requested=sum(j[3]-j[2] for j in jobs),seconds=time.monotonic()-started)),flush=True)
    records=[]
    for w in chosen:
        final=Path(w['path']);expected=w['hash'].removeprefix('sha256:')
        if not (final.exists() and final.stat().st_size==w['size'] and digest(final)==expected):
            tmp=final.with_suffix('.pending')
            with tmp.open('wb') as f:
                for p in sorted((parts/expected).glob('*.part')):
                    with p.open('rb') as source:
                        for b in iter(lambda:source.read(1024**2),b''):f.write(b)
                f.flush();os.fsync(f.fileno())
            if tmp.stat().st_size!=w['size'] or digest(tmp)!=expected:raise ValueError('Locked wheel SHA256 mismatch: '+w['name'])
            os.replace(tmp,final)
        records.append(dict(name=w['name'],path=str(final),bytes=w['size'],sha256=expected,source=w['url']))
    result=dict(passed=True,records=records,lock_sha256=digest(WORK/'env/local_training/uv.lock'),seconds=time.monotonic()-started)
    pending=wh/(args.receipt_name+'.pending')
    with pending.open('w') as f:
        f.write(json.dumps(result,indent=2)+'\n');f.flush();os.fsync(f.fileno())
    os.replace(pending,wh/args.receipt_name)
    print(json.dumps(dict(event='all_wheels_verified',count=len(records),seconds=result['seconds'])),flush=True)


if __name__=='__main__':main()
