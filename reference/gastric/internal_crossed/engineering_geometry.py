from abl_utils import *
from independent_geometry import audit_relations

def calibrate():
    records=[]
    for patient in read(OUT/'K1_CALIBRATION_SELECTION.json')['patients']:
        rec=frame(OUT/'actual_cases.tsv').set_index('patient_id').loc[patient];task=read(rec.task_path)
        patch=frame(Path(task['prepared_dir'])/'valid_patch_support.parquet');geom=read(RUN/'cache'/patient/'geometry_reuse.json');data=load(geom['source']);cache={}
        for folder in [RUN/'cache'/patient/'zero',*sorted((RUN/'datasets/calibration').glob(patient+'*'))]:
            check=audit_relations(folder,patch,data[2],data[1],cache);records.append(dict(patient_id=patient,folder=str(folder),**check))
            say('ENGINE_GEOMETRY_CALIBRATION',patient=patient,folder=str(folder),**check)
    assert len(records)==9
    js(OUT/'ENGINE_GEOMETRY_CALIBRATION.json',dict(passed=True,checks=records,validator_sha256=sha(RUN/'code/independent_geometry.py')))

if __name__=='__main__':calibrate()
