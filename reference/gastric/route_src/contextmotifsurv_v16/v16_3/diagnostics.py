"""Two registered global refits; alignment learned on training physical patches."""
from pathlib import Path
from fractions import Fraction
import math
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from . import common as c
from . import frontend as f
from . import global_validation as g

def area_alignment(area):
    """Maximum overlap, deterministic lexicographic optimum; no epsilon tie."""
    area=np.asarray(area,float)
    def best(left,right):
        if not left:return Fraction(0)
        a,b=linear_sum_assignment(area[np.ix_(left,right)],maximize=True)
        return sum((Fraction.from_float(float(area[left[i],right[j]])) for i,j in zip(a,b)),Fraction(0))
    left=list(range(20)); remaining=list(range(20)); target=best(left,remaining); mapping={}
    for state in left:
        for right in remaining:
            rest=[x for x in remaining if x!=right]
            if Fraction.from_float(float(area[state,right]))+best(left[state+1:],rest)==target:
                mapping[state]=right
                target-=Fraction.from_float(float(area[state,right]));remaining=rest;break
        else:raise RuntimeError('exact canonical training overlap alignment failed')
    return mapping

def run_global_diagnostic(seed):
    if seed not in (23,37): raise ValueError(seed)
    task=f'global_diagnostic/seed{seed:03d}'
    try: return c.load_json(f.latest_completed(task)/'diagnostic_summary.json')
    except FileNotFoundError: pass
    with f.attempt(task) as (out,receipt):
        rows,matrix,patients,reference=g.load_inputs(); rows=rows.copy();x=np.array(matrix[:,:1536],copy=True)
        baseline_rows=rows.copy(); baseline=np.load(g.BASELINE/'all_labels.int32.npy')
        fixed=f.fixed_assets();patchmaps={};baseline_patchmaps={};replacement_records=[]
        for item in fixed.itertuples(index=False):
            new=f.latest_completed(f'local_seed/{item.wsi_id}/seed{seed:03d}')
            desc=np.load(new/'local_descriptors_3072.float64.npy')
            summary=pd.read_csv(new/'local_cluster_summary.tsv',sep='\t').sort_values('local_id')
            ix=np.flatnonzero(rows.wsi_id.eq(item.wsi_id).to_numpy())
            assert len(ix)==50 and summary.local_id.tolist()==list(range(50))
            x[ix]=desc[:,:1536]
            for column in ['local_dictionary_version','local_key','effective_area_um2']:
                rows.loc[ix,column]=summary[column].to_numpy()
            patchmaps[item.wsi_id]=pd.read_parquet(new/'all_valid_patch_local_mapping.parquet')
            baseline_patchmaps[item.wsi_id]=pd.read_parquet(item.patch_local_mapping_path)
            replacement_records.append({'wsi_id':item.wsi_id,'role':item.role,'fit_input_replaced':item.role=='training','reference_evaluation_dictionary_replaced':item.role=='old_reference','local_seed':seed,'directory':str(new)})
        c.write_tsv(out/'replacement_manifest.tsv',replacement_records)
        receipt['global_main_fits_started']=1
        fit=g.fit_global(rows,x,dict.fromkeys(patients,1),patients,11,out/'fit')
        labels=np.load(out/'fit/all_labels.int32.npy')
        # Unchanged dictionaries have identical per-patch state pairs, allowing
        # exact local-area compression; only changed training WSIs need joins.
        area=np.zeros((20,20),float); changed=set(fixed.query("role=='training'").wsi_id)
        total=rows.query("role=='training'").groupby('patient_id').effective_area_um2.sum().to_dict()
        train=rows.role.eq('training') & ~rows.wsi_id.isin(changed)
        for i in np.flatnonzero(train.to_numpy()):
            area[baseline[i],labels[i]]+=float(rows.iloc[i].effective_area_um2)/total[rows.iloc[i].patient_id]/356
        for wsi in sorted(changed):
            old=baseline_patchmaps[wsi];new=patchmaps[wsi]
            joined=old[['patch_id','local_id','effective_valid_tissue_area_um2']].merge(new[['patch_id','local_id']],on='patch_id',suffixes=('_old','_new'),validate='one_to_one',sort=False)
            assert len(joined)==len(old)==len(new) and np.array_equal(joined.patch_id,old.patch_id)
            ix=np.flatnonzero(rows.wsi_id.eq(wsi));pid=str(rows.iloc[ix[0]].patient_id)
            left=baseline[ix][joined.local_id_old.to_numpy(int)];right=labels[ix][joined.local_id_new.to_numpy(int)]
            weights=joined.effective_valid_tissue_area_um2.to_numpy(float)/total[pid]/356
            np.add.at(area,(left,right),weights)
        assert math.isclose(math.fsum(area.ravel()),1,abs_tol=1e-12)
        mapping=area_alignment(area);inverse={right:left for left,right in mapping.items() if area[left,right]>0}
        np.save(out/'training_physical_patch_overlap_area.float64.npy',area)
        c.write_tsv(out/'training_locked_alignment.tsv',[{'baseline_state':left,'new_state':right if area[left,right]>0 else None,'overlap':area[left,right],'status':'matched' if area[left,right]>0 else 'unmatched'} for left,right in mapping.items()])
        c.write_json(out/'alignment_lock.json',{'UTC':c.now(),'learned_from':'training physical patch overlaps only','reference_used':False,'mapping':inverse})
        baseline_ref=g.reference_labels(baseline_rows,baseline,reference)
        newref=np.empty(len(reference),np.int32)
        patient_metrics=[]
        for wsi in reference.wsi_id.unique():
            take=reference.wsi_id.eq(wsi).to_numpy();rr=reference.loc[take];ix=np.flatnonzero(rows.wsi_id.eq(wsi))
            if wsi in patchmaps:
                keys=rr[['patch_id']].merge(patchmaps[wsi][['patch_id','local_id']],on='patch_id',how='left',validate='one_to_one',sort=False)
                assert keys.local_id.notna().all() and np.array_equal(keys.patch_id,rr.patch_id)
                newref[take]=labels[ix][keys.local_id.to_numpy(int)]
            else:newref[take]=labels[ix][rr.local_id.to_numpy(int)]
        mapped=np.asarray([inverse.get(int(s),-1) for s in newref],np.int32)
        weights=g.reference_weights(reference)
        for pid in sorted(reference.patient_id.unique()):
            q=reference.patient_id.eq(pid).to_numpy();a=reference.loc[q,'effective_valid_tissue_area_um2'].to_numpy(float)
            patient_metrics.append({'patient_id':pid,'positions':int(q.sum()),'ARI':adjusted_rand_score(baseline_ref[q],newref[q]),'training_aligned_area_agreement':float(a[mapped[q]==baseline_ref[q]].sum()/a.sum())})
        np.save(out/'reference_labels.int32.npy',newref);np.save(out/'reference_training_aligned_labels.int32.npy',mapped)
        c.write_tsv(out/'reference_patient_metrics.tsv',patient_metrics)
        for item in fixed.itertuples(index=False):
            patch=patchmaps[item.wsi_id].copy();ix=np.flatnonzero(rows.wsi_id.eq(item.wsi_id))
            raw=labels[ix][patch.local_id.to_numpy(int)]
            patch['refit_raw_state']=raw;patch['final_global_state']=[inverse.get(int(s),-1) for s in raw]
            # Regions must retain all raw states even for an unmatched alignment.
            path=out/'patch_labels'/f'{item.wsi_id}.parquet';path.parent.mkdir(exist_ok=True)
            patch.to_parquet(path,index=False)
        result={'seed_local':seed,'seed_global':11,'status':'complete','fit':fit,'training_overlap_objective':sum(area[s,t] for s,t in mapping.items()),'reference_positions':len(reference),'ordinary_unweighted_reference_ARI':float(adjusted_rand_score(baseline_ref,newref)),'training_aligned_reference_area_agreement':float(weights[mapped==baseline_ref].sum()),'training_only_matching':True,'spatial_status':'pending','output_dir':str(out)}
        c.write_json(out/'diagnostic_summary.json',result);receipt['global_main_fits_completed']=1
    return result
