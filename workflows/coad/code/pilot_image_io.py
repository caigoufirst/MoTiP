#!/usr/bin/env python3
"""Three-patient image decoding/resource pilot, never a scientific pipeline pilot."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from verify_wsi import atomic_json, digest

WORK = Path(__file__).resolve().parents[1]


def decode(row):
    import openslide
    from PIL import Image, ImageStat
    p = Path(row['path'])
    stat_before = p.stat()
    hashes = WORK/'receipts/wsi_hashes'/f"{row['file_id']}.json"
    source_hash = None
    if hashes.exists():
        r = json.loads(hashes.read_text())
        if r['passed'] and r['input']['bytes']==stat_before.st_size and r['input']['mtime_ns']==stat_before.st_mtime_ns:
            source_hash=r['sha256']
    if source_hash is None:
        source_hash = digest(p)
    code_hash = digest(__file__)
    receipt = WORK/'receipts/pilot'/f"{row['patient_id']}.json"
    identity = dict(path=str(p), source_sha256=source_hash, bytes=stat_before.st_size,
                    mtime_ns=stat_before.st_mtime_ns, pilot_code_sha256=code_hash,
                    plan_sha256=digest(WORK/'locks/pilot_plan.json'))
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old.get('input') == identity and old.get('passed') and all(
                Path(a['path']).is_file() and digest(a['path'])==a['sha256'] for a in old['artifacts']):
            print(json.dumps(dict(patient_id=row['patient_id'], reused=True)))
            return
    start = time.monotonic()
    repeats, geometry = [], []
    preview = WORK/'audit/pilot_previews'/f"{row['patient_id']}.png"
    preview.parent.mkdir(exist_ok=True)
    thumbnail_stats = None
    for repeat in range(2):
        current = []
        with openslide.OpenSlide(str(p)) as slide:
            mx, my = float(slide.properties['openslide.mpp-x']), float(slide.properties['openslide.mpp-y'])
            if not all(math.isfinite(v) and 0.1 <= v <= 1.0 for v in (mx,my)):
                raise ValueError('MPP missing or outside reference interval')
            w, h = slide.dimensions
            if repeat == 0:
                thumb = slide.get_thumbnail((1024,1024)).convert('RGB')
                pending = preview.with_suffix('.png.pending')
                thumb.save(pending, format='PNG')
                pending.replace(preview)
                summary=ImageStat.Stat(thumb)
                thumbnail_stats=dict(width=thumb.width,height=thumb.height,channel_means=summary.mean,
                                     channel_stddev=summary.stddev)
            for fy in (0.25,0.5,0.75):
                for fx in (0.25,0.5,0.75):
                    nw, nh = round(112/mx), round(112/my)
                    x, y = round(fx*w-nw/2), round(fy*h-nh/2)
                    img=slide.read_region((x,y),0,(nw,nh)).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
                    current.append(hashlib.sha256(img.tobytes()).hexdigest())
                    if repeat==0:
                        geometry.append(dict(x_level0=x,y_level0=y,native_width=nw,native_height=nh,
                                             mpp_x=mx,mpp_y=my,nominal_core_um=112,target_mpp_um=0.5,
                                             actual_width_um=nw*mx,actual_height_um=nh*my,
                                             output_width=224,output_height=224))
        repeats.append(current)
    after=p.stat()
    stable=(stat_before.st_size,stat_before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    result=dict(patient_id=row['patient_id'],input=identity,passed=stable and repeats[0]==repeats[1],
                independent_reopen_replay_exact=repeats[0]==repeats[1],source_stat_unchanged=stable,
                decode_passes=2,patches_per_pass=9,patch_rgb_sha256=repeats,
                geometry=geometry,thumbnail_statistics=thumbnail_stats,
                elapsed_decode_seconds=time.monotonic()-start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                artifacts=[dict(path=str(preview),bytes=preview.stat().st_size,sha256=digest(preview))],
                encoder_executed=False,model_fitted=False,scientific_tissue_QC_executed=False,
                scientific_edit_restoration_executed=False,
                scope='engineering image IO only; true MPP and reference BILINEAR resize; not full scientific pilot')
    atomic_json(receipt,result)
    print(json.dumps(dict(patient_id=row['patient_id'],passed=result['passed'],reused=False)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--patient')
    args=ap.parse_args()
    plan=json.loads((WORK/'locks/pilot_plan.json').read_text())
    rows=plan['patients']
    if len(rows)>3:
        raise ValueError('At most three patients')
    if args.patient:
        decode(next(r for r in rows if r['patient_id']==args.patient))
        return
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',BLIS_NUM_THREADS='1')
    for row in rows:
        subprocess.run([sys.executable,__file__,'--patient',row['patient_id']],check=True,env=env)
    results=[json.loads((WORK/'receipts/pilot'/f"{r['patient_id']}.json").read_text()) for r in rows]
    atomic_json(WORK/'audit/pilot_image_io.json',dict(patients=len(results),passed=all(r['passed'] for r in results),
                records=results,gpu_workers=0,cpu_workers=1,blas_threads=1,
                pilot_scope='image_IO_only',features_graphs_and_perturbation_pilot_complete=False,
                actual_model_memory_time_and_storage_estimate_available=False))


if __name__=='__main__':
    main()
