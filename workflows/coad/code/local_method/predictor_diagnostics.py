"""Unmodified OOF predictions; training-censoring metrics and calibration."""
from .runtime import *
single_threads()
import numpy as np
from sksurv.metrics import brier_score,concordance_index_ipcw
from sksurv.nonparametric import CensoringDistributionEstimator
from .selection_core import calibration


def evaluate(training_y,test_y,survival730,patient_ids,kind,fold):
    s=np.asarray(survival730,float);y=np.asarray(test_y)
    if len(patient_ids)!=len(s) or len(set(patient_ids))!=len(s) or not np.isfinite(s).all() or np.any((s<0)|(s>1)):
        raise ValueError('Incomplete/invalid frozen baseline probabilities')
    result=dict(kind=kind,fold=int(fold),n_patients=len(s),n_events=int(y['event'].sum()),n_events_at_730=int((y['event']&(y['time']<=730)).sum()),patient_ids=list(patient_ids),metrics={},calibration_applied=False)
    for name,fn in [('C_IPCW730',lambda:float(concordance_index_ipcw(training_y,y,1-s,tau=730.)[0])),('Brier730',lambda:float(brier_score(training_y,y,s,730.)[1][0]))]:
        try:
            value=fn()
            if not np.isfinite(value):raise ValueError('Nonfinite metric')
            result['metrics'][name]=dict(status='estimable',value=value,n_patients=len(s))
        except Exception as ex:result['metrics'][name]=dict(status='not_estimable',value=None,reason=repr(ex),n_patients=len(s))
    w=np.zeros(len(s));event=y['event']&(y['time']<=730);after=y['time']>730
    try:
        if np.max(training_y['time'])<=730:raise ValueError('Training followup does not support 730 days')
        km=CensoringDistributionEstimator().fit(training_y);gt=float(km.predict_proba(np.array([730.]))[0])
        ge=km.predict_proba(y['time'][event])
        if gt<=0 or np.any(ge<=0):raise ValueError('Training censoring survival zero at required horizon')
        w[event]=1/ge;w[after]=1/gt
        if not w.sum() or len(np.unique((y['event']&(y['time']<=730))[w>0]))<2:raise ValueError('Diagnostic calibration needs both observed outcomes')
        cal=calibration(1-s,y,w);cal.update(n_patients_nonzero_weight=int((w>0).sum()),weight_sum=float(w.sum()))
        result['calibration']=cal
    except Exception as ex:result['calibration']=dict(calibration_status='not_estimable',reason=repr(ex),n_patients_nonzero_weight=int((w>0).sum()),calibration_applied_to_predictions=False)
    result['calibration_weights']=w;result['risk730']=1-s
    return result
