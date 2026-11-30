"""Complete included-WSI and immutable derived-source identity audit."""
from common import *

def main():
    if (OUT/'SOURCE_IDENTITY_COMPLETE.json').exists():
        assert read(OUT/'SOURCE_IDENTITY_COMPLETE.json')['passed']
        return
    cases=frame(OUT/'actual_cases.tsv');cohort=frame(CFG['sources']['cohort']).sort_values('row_index').reset_index(drop=True)
    rows=[];dependencies=[]
    for r in cases.itertuples():
        t=read(r.task_path);assert t['patient_id']==r.patient_id and t['wsi_id']==r.wsi_id
        assert t['tss']==r.source_id and cohort.iloc[int(r.row_index)].source_id==r.source_id
        assert t['assignment_path']==r.assignment_path and sha(r.assignment_path)==r.assignment_sha256
        assert t['assignment_contract_id']==t['state_assignment_id']
        inputs=json.loads(t['source_inputs_json'])
        for item in inputs:
            p=Path(item['path']);assert p.is_file(),p
            actual=p.stat();assert actual.st_size==item['size'],(r.patient_id,p,actual.st_size,item['size'])
            dependencies.append(dict(patient_id=r.patient_id,wsi_id=r.wsi_id,path=str(p),bytes=actual.st_size,sha256=sha(track(p)),
                declared_size_exact=True,declared_mtime_equal=actual.st_mtime_ns==item['mtime_ns'],declared_inode_not_used_as_content_identity=True))
        wsi=Path(r.wsi_path);assert wsi.is_file() and wsi.stat().st_size==int(r.wsi_bytes)
        rows.append(dict(patient_id=r.patient_id,source_id=r.source_id,cohort=r.cohort,row_index=int(r.row_index),wsi_id=r.wsi_id,
            all_included_wsi_json=r.all_included_wsi_json,task_sha256=sha(r.task_path),assignment_sha256=r.assignment_sha256,
            dictionary_id=t['dictionary_id'],assignment_contract_id=t['assignment_contract_id'],source_fingerprint=t['source_fingerprint'],
            source_inputs_manifest_sha256=hashlib.sha256(t['source_inputs_json'].encode()).hexdigest(),derived_source_files=len(inputs),
            original_WSI_path=str(wsi),original_WSI_size_exact=True,original_WSI_content_rehashed=False,
            frozen_derived_inputs_hashed=True,patient_WSI_source_and_model_row_exact=True))
    save('WSI_SOURCE_IDENTITY.tsv',rows);save('DERIVED_SOURCE_IDENTITY.tsv',dependencies)
    js(OUT/'SOURCE_IDENTITY_COMPLETE.json',dict(passed=True,at=now(),patients=len(rows),all_included_WSI= len(rows),derived_files=len(dependencies),
        used_frozen_derived_sources_hashed=True,raw_WSI_identity='patient+WSI+source+path+exact_bytes; raw_image_content_not_reextracted_or_rehashed'))

if __name__=='__main__':main()
