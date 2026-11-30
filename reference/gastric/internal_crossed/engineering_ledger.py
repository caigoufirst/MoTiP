"""Validate the imported complete contribution ledger on fixed historical calibration states."""
from abl_utils import *
from repository import Repository
from frozen_forward import FrozenForward
from tissue_ledgers import input_ledger
from forward_audit import audited_call

def calibrate():
    ds=Repository();b=next(iter(ds.bundles.values()));ff=FrozenForward(ds)
    mapping=frame(OUT/'support_coordinate_mapping.tsv');ranges=frame(OUT/'frozen_training_input_ranges.parquet');rows=[]
    for patient in read(OUT/'K1_CALIBRATION_SELECTION.json')['patients']:
        rec=ds.cases[ds.cases.patient_id.eq(patient)].iloc[0];zero=load(RUN/'cache'/patient/'zero/features.pkl.gz')
        p0=audited_call('engineering_historical_ledger_baseline',patient,'baseline',ff.model,b,zero,int(rec.row_index))
        for c in read(RUN/'datasets/patients'/patient/'K1_COMPLETE.json')['calibrations']:
            mid=c['mask_id'];features=load(H/'datasets/states'/mid/'features.pkl.gz')
            p=audited_call('engineering_historical_ledger_edited',patient,mid,ff.model,b,features,int(rec.row_index))
            ledger,summary=input_ledger(ds,b,p0,p,PRIMARY,mid,patient,mapping,ranges)
            old=frame(H/'datasets/states'/mid/'responses.tsv');old=old[old.model_identity.eq(PRIMARY)].iloc[0]
            assert abs((p['eta']-p0['eta'])-old.delta_eta)<=1e-10 and summary['ledger_error']<=1e-10
            rows.append(dict(patient_id=patient,state_id=mid,passed=True,ledger_error=summary['ledger_error']))
    assert len(rows)==6
    js(OUT/'ENGINE_LEDGER_CALIBRATION.json',dict(passed=True,at=now(),checks=rows,new_candidate_predictions=0))

if __name__=='__main__':calibrate()
