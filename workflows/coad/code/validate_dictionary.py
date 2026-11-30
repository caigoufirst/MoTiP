#!/usr/bin/env python3
"""Synthetic K50/PCA32/G20 fixtures and direct independent distance checks."""
from local_method.runtime import *
single_threads()
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from local_method import image_core as im
from local_method.dictionary import fit_global,patch_assignment


def main():
    rng=np.random.RandomState(20261030);checks=[]
    def check(name,passed,**detail):
        checks.append(dict(name=name,passed=bool(passed),**clean(detail)))
        if not passed:raise AssertionError(name)
    try:
        centers=rng.normal(size=(50,1536));x=im.normalize_core((centers[np.repeat(np.arange(50),4)]+rng.normal(0,.01,(200,1536))).astype(np.float32))
        km=KMeans(n_clusters=50,init='k-means++',n_init=20,max_iter=300,tol=1e-4,random_state=11,copy_x=True,algorithm='lloyd').fit(x)
        labels,dist=im.nearest_centers(x,km.cluster_centers_);area=rng.randint(1,1000,len(x)).astype(float)
        dd,records=im.all_member_descriptors(x,labels,area,50)
        direct=np.empty((50,3072))
        for j in range(50):
            xx=x[labels==j];a=area[labels==j];mean=np.average(xx,axis=0,weights=a);var=np.average((xx-mean)**2,axis=0,weights=a)
            direct[j]=np.r_[mean,np.sqrt(var)]
        check('K50_all_member_weighted_descriptor_vs_independent_average',np.allclose(dd,direct,rtol=1e-12,atol=1e-12),max_error=float(abs(dd-direct).max()),clusters=len(records))
        rows=pd.DataFrame([dict(patient_id=p,wsi_id=p,local_dictionary_version='synthetic',local_id=k,effective_area_um2=float(k+1)) for p in ['a','b','c','heldout'] for k in range(50)])
        xx=rng.normal(size=(len(rows),1536));tr=['a','b','c']
        one=fit_global(rows,xx,tr,WORK/'audit/dictionary_fixture/original',purpose='synthetic_validation')
        changed=xx.copy();changed[150:]=1e4+rng.normal(size=(50,1536))
        two=fit_global(rows,changed,tr,WORK/'audit/dictionary_fixture/changed_heldout',purpose='synthetic_validation')
        errs={key:float(abs(one[key]-two[key]).max(initial=0)) for key in ['mean','std','basis','centers','singular']}
        check('full_PCA32_G20_fit_invariant_to_heldout_feature_change',max(errs.values())==0.,errors=errs)
        assigned=patch_assignment(x,one)
        z=((x-one['mean'])/one['std'])@one['basis'].T
        direct=((z[:,None,:].astype(np.longdouble)-one['centers'][None,:,:].astype(np.longdouble))**2).sum(2)
        ranks=np.argsort(direct,axis=1,kind='stable')
        check('full20_nearest_runner_up_vs_longdouble',np.array_equal(assigned['labels'],ranks[:,0]) and np.array_equal(assigned['runner_up'],ranks[:,1]),
              max_error=assigned['max_distance_error'])
        check('PCA32_orthonormal_basis',np.allclose(one['basis']@one['basis'].T,np.eye(32),atol=1e-12,rtol=1e-12))
    except Exception as ex:
        atomic_json(WORK/'audit/DICTIONARY_NUMERIC_VALIDATION.json',dict(passed=False,checks=checks,error=repr(ex)));raise
    result=dict(passed=True,checks=checks,at=now(),scope='synthetic independent fixtures only',
        COAD_data_used=False,model_training_for_scientific_evaluation=False,code_sha256=sha(__file__),dictionary_sha256=sha(WORK/'code/local_method/dictionary.py'))
    atomic_json(WORK/'audit/DICTIONARY_NUMERIC_VALIDATION.json',result);log('dictionary_numeric_checks_passed',checks=len(checks))


if __name__=='__main__':main()
