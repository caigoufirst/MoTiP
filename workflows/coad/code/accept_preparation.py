#!/usr/bin/env python3
"""Independent preparation audit. This is not C6 scientific acceptance."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tarfile
import tempfile
import time

WORK=Path(__file__).resolve().parents[1]
BUNDLE=Path('/ics/yixuandai/dyx/cross_cancer/MOTIF_CROSS_CANCER_V1')
RAW=Path('/ics/yixuandai/MOTIF-TCGA-DATA/TCGA-COAD')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
    return h.hexdigest()


def tsv(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f,delimiter='\t'))


def member(archive,name):
    with tarfile.open(archive) as tf:
        return list(csv.DictReader(io.TextIOWrapper(tf.extractfile(name),encoding='utf-8-sig'),delimiter='\t'))


def finite(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError):return None


def independent_tiff_header(path):
    """Read TIFF IFD0 using struct only; independently verify OpenSlide MPP/dimensions."""
    with Path(path).open('rb') as f:
        byte_order=f.read(2)
        endian={'II':'<','MM':'>'}[byte_order.decode('ascii')]
        version=struct.unpack(endian+'H',f.read(2))[0]
        if version==42:
            offset=struct.unpack(endian+'I',f.read(4))[0]
            count_fmt,entry_fmt,inline='H','HHII',4
        elif version==43:
            size,reserved=struct.unpack(endian+'HH',f.read(4))
            if (size,reserved)!=(8,0):raise ValueError('Unsupported BigTIFF header')
            offset=struct.unpack(endian+'Q',f.read(8))[0]
            count_fmt,entry_fmt,inline='Q','HHQQ',8
        else:raise ValueError('Not TIFF/BigTIFF')
        f.seek(offset)
        count=struct.unpack(endian+count_fmt,f.read(struct.calcsize(count_fmt)))[0]
        if count>4096:raise ValueError('Unreasonable IFD0 count')
        entry_size=struct.calcsize(entry_fmt)
        entries=[f.read(entry_size) for _ in range(count)]
        values={}
        for entry in entries:
            tag,kind,n,value=struct.unpack(endian+entry_fmt,entry)
            if tag not in (256,257,270):continue
            units={1:1,2:1,3:2,4:4,16:8}
            if kind not in units:raise ValueError('Unexpected TIFF field type')
            length=n*units[kind]
            if length>4*1024**2:raise ValueError('Metadata field unexpectedly large')
            if length<=inline:blob=entry[-inline:][:length]
            else:
                f.seek(value);blob=f.read(length)
            if len(blob)!=length:raise ValueError('Truncated TIFF metadata')
            if tag==270:values[tag]=blob.rstrip(b'\0').decode('utf-8',errors='replace')
            else:values[tag]=struct.unpack(endian+{3:'H',4:'I',16:'Q'}[kind],blob)[0]
        description=values.get(270,'')
        m=re.search(r'(?:^|\|)\s*MPP\s*=\s*([0-9.eE+-]+)',description)
        return dict(width=values.get(256),height=values.get(257),
                    aperio_mpp=float(m.group(1)) if m else None,
                    description_sha256=hashlib.sha256(description.encode()).hexdigest())


def check_atomic_recovery():
    """Kill a new child writer in this run's temp directory, then recover its receipt."""
    fixture=Path(tempfile.mkdtemp(prefix='atomic_recovery_',dir=WORK/'audit'))
    final=fixture/'receipt.json'
    pending=fixture/'receipt.json.pending'
    marker=fixture/'partial_write_ready'
    final.write_text('{"generation": 1}\n')
    code="""import os,sys,time\nfrom pathlib import Path\np=Path(sys.argv[1])\nf=(p/'receipt.json.pending').open('w')\nf.write('{\"generation\": 2, \"unfinished\":');f.flush();os.fsync(f.fileno())\n(p/'partial_write_ready').write_text('ready')\ntime.sleep(30)\n"""
    child=subprocess.Popen([sys.executable,'-c',code,str(fixture)])
    deadline=time.monotonic()+10
    while not marker.exists() and child.poll() is None and time.monotonic()<deadline:
        time.sleep(0.02)
    if not marker.exists():
        child.terminate();child.wait();raise RuntimeError('Recovery fixture did not reach partial write')
    child.terminate();child.wait(timeout=10)
    retained=json.loads(final.read_text())=={'generation':1}
    partial_existed=pending.exists()
    sys.path.insert(0,str(WORK/'code'))
    from verify_wsi import atomic_json
    atomic_json(final,{'generation':2,'complete':True})
    recovered=json.loads(final.read_text())=={'generation':2,'complete':True}
    return dict(passed=retained and partial_existed and recovered,child_returncode=child.returncode,
                previous_complete_receipt_survived=retained,partial_write_present=partial_existed,
                atomic_recovery_succeeded=recovered,fixture_directory=str(fixture),
                scope='preparation receipt writer only; NOT physical graph edit/restore')


def main():
    checks,errors={},[]
    def verify(name,condition,detail=None):
        checks[name]=dict(passed=bool(condition),detail=detail)
        if not condition:errors.append(name)
    supplied=tsv(BUNDLE/'data/clinical_coad.xls')
    clinical={r['Id']:r for r in supplied}
    sources=json.loads((WORK/'audit/source_identity.json').read_text())
    verify('source_file_sha256_unchanged',all(sha(r['path'])==r['sha256'] for r in sources['files'] if '::' not in r['path']))
    verify('supplied_clinical_unique_ids',len(supplied)==len(clinical)==459)
    meta=json.loads((RAW/'metadata.cart.2023-04-26.json').read_text())
    samples={r['sample_id']:r for r in member(RAW/'biospecimen.cart.2023-04-26.tar.gz','sample.tsv')}
    slides={r['slide_id']:r for r in member(RAW/'biospecimen.cart.2023-04-26.tar.gz','slide.tsv')}
    primary_patients=set(); image_patients=set(); primary_files=set()
    for m in meta:
        ent=m['associated_entities'][0]
        s=slides[ent['entity_id']]
        image_patients.add(s['case_submitter_id'])
        if samples[s['sample_id']]['sample_type']=='Primary Tumor':
            primary_patients.add(s['case_submitter_id']);primary_files.add(m['file_id'])
    expected={pid for pid,r in clinical.items() if pid in primary_patients and r['fustat'] in ('0','1')
              and finite(r['futime']) is not None and finite(r['futime'])>0}
    intake=tsv(WORK/'audit/patient_intake.tsv')
    observed={r['patient_id'] for r in intake if r['preliminary_survival_candidate']=='True'}
    verify('independent_candidate_set_matches',expected==observed,dict(n=len(expected),events=Counter(clinical[p]['fustat'] for p in expected)))
    verify('all_patient_categories_retained',{r['patient_id'] for r in intake}==set(clinical)|image_patients)
    mapping=tsv(WORK/'audit/patient_slide_map.tsv')
    verify('all_local_slides_retained',len(mapping)==len(meta)==451 and {r['path'] for r in mapping}=={str(p) for p in RAW.rglob('*.svs')})
    verify('metastatic_slide_not_ranked',all(not r['selection_rank_before_pixel_QC'] for r in mapping if r['file_id'] not in primary_files))
    bypatient=defaultdict(list)
    for r in mapping:
        if r['file_id'] in primary_files:bypatient[r['patient_id']].append(r)
    ranks_ok=True
    for pid,rows in bypatient.items():
        ordered=sorted(rows,key=lambda r:(hashlib.sha256(f"{pid}|{r['slide_id']}".encode()).hexdigest(),r['file_id']))
        ranks_ok &= all(int(r['selection_rank_before_pixel_QC'])==i for i,r in enumerate(ordered,1))
    verify('stable_outcome_blind_slide_ranks',ranks_ok)
    raw=defaultdict(list)
    for r in member(RAW/'clinical.cart.2023-04-26.tar.gz','clinical.tsv'):raw[r['case_submitter_id']].append(r)
    agreements=[]
    for pid in expected:
        c=clinical[pid]; rr=raw[pid]
        ev={r['vital_status'] for r in rr}
        field='days_to_death' if c['fustat']=='1' else 'days_to_last_follow_up'
        agreements.append(ev=={{'0':'Alive','1':'Dead'}[c['fustat']]} and finite(c['futime']) in {finite(r[field]) for r in rr})
    verify('candidate_clinical_recomputed_against_GDC',all(agreements))
    verify('invalid_time_event_conflicts_preserved',
           {r['patient_id'] for r in tsv(WORK/'audit/clinical_discrepancies.tsv')}=={'TCGA-AA-A03F','TCGA-G4-6302','TCGA-AA-3521'})
    integrity=json.loads((WORK/'audit/wsi_integrity.json').read_text())
    manifest={r['id']:r for r in tsv(RAW/'gdc_manifest_20230426_coad.txt')}
    verify('full_WSI_hash_receipts_match_GDC_manifest',len(integrity['records'])==451 and integrity['passed'] and all(
        r['observed_md5']==manifest[r['file_id']]['md5'] and r['input']['bytes']==int(manifest[r['file_id']]['size'])
        and Path(r['input']['path']).stat().st_mtime_ns==r['input']['mtime_ns'] for r in integrity['records']))
    headers=json.loads((WORK/'audit/wsi_headers.json').read_text())
    byfile={m['file_id']:RAW/m['file_id']/m['file_name'] for m in meta}
    independent=[]
    for h in headers['records']:
        try:
            t=independent_tiff_header(byfile[h['file_id']])
            mpp_agrees = (t['aperio_mpp'] is None and h['mpp_x'] is None and h['mpp_y'] is None) or (
                t['aperio_mpp'] is not None and h['mpp_x'] is not None and h['mpp_y'] is not None and
                abs(t['aperio_mpp']-h['mpp_x'])<1e-9 and abs(t['aperio_mpp']-h['mpp_y'])<1e-9)
            ok=(h['header_opened'] and (t['width'],t['height'])==(h['width'],h['height']) and mpp_agrees)
            independent.append(dict(file_id=h['file_id'],passed=ok,**t))
        except Exception as ex:independent.append(dict(file_id=h['file_id'],passed=False,error=repr(ex)))
    verify('independent_TIFF_dimensions_and_MPP',len(independent)==451 and all(r['passed'] for r in independent))
    (WORK/'audit/independent_tiff_headers.json').write_text(json.dumps(independent,indent=2)+'\n')
    pilot=json.loads((WORK/'audit/pilot_image_io.json').read_text())
    plan=json.loads((WORK/'locks/pilot_plan.json').read_text())
    verify('pilot_limit_and_fixed_IDs',pilot['patients']==len(pilot['records'])==3 and
           {r['patient_id'] for r in pilot['records']}=={r['patient_id'] for r in plan['patients']})
    verify('pilot_decode_and_reopen_replay',pilot['passed'] and all(r['independent_reopen_replay_exact'] for r in pilot['records']))
    verify('pilot_artifacts_rehashed',all(sha(a['path'])==a['sha256'] for r in pilot['records'] for a in r['artifacts']))
    verify('no_scientific_results_claimed',not pilot['features_graphs_and_perturbation_pilot_complete'] and
           not any(r['encoder_executed'] or r['model_fitted'] or r['scientific_edit_restoration_executed'] for r in pilot['records']))
    recover=check_atomic_recovery()
    verify('real_process_interruption_and_receipt_recovery',recover['passed'],recover)
    verify('sealed_bundle_still_valid',subprocess.run([sys.executable,str(BUNDLE/'tools/verify_bundle.py'),str(BUNDLE)],
        stdout=(WORK/'audit/bundle_verification.json').open('w')).returncode==0)
    result=dict(scope='C0_PREPARATION_ONLY_NOT_C6',passed=not errors,checks=checks,errors=errors,
                scientific_acceptance_complete=False,full_WSI_hash_recomputed_independently=False,
                WSI_integrity_acceptance='Independently checked all stored full-byte receipts against GDC manifest; not a second 258 GiB hash pass',
                independent_header_reader='stdlib TIFF/BigTIFF IFD0 parser, no OpenSlide import',
                code_sha256=sha(__file__))
    target=WORK/'PREPARATION_ACCEPTANCE.json'
    temp=target.with_suffix('.json.pending')
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');temp.replace(target)
    print(json.dumps(dict(passed=result['passed'],checks=len(checks),errors=errors),ensure_ascii=False))
    return 0 if result['passed'] else 2


if __name__=='__main__':raise SystemExit(main())
