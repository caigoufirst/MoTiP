"""Exact PCA back-projection of immutable historical tissue models; descriptive only."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_targeted_three_v2_20260923/source')
sys.path.insert(0,str(SRC))
import experiment as original
import coarse_experiment as coarse
import new_features as nf
from legacy_features import coarse_raw
from methods import np,pd
AREA=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_area_refinement_v1_20260923')
COARSE=Path('/data1/yixuandai/contextmotifsurv_v16_tissue_coarse_refinement_v1_20260923')
MODELS={'M0_COARSE_ONLY':(COARSE,'A'),'M0_AREA_ON':(AREA,'A'),'M0_REG_ON':(AREA,'A'),
        'M1_AREA_ON':(AREA,'B'),'M1_AREA_LOCAL_ON':(AREA,'B')}

def labels(d,st):
    ids=st['ids']; n=len(ids)
    if st['kind']=='area_local':
        return [('coverage',int(i)) for i in ids]+[('concentration',int(i)) for i in ids]+\
               [('valid_fraction',int(i)) for i in range(len(d.root_gg))]+[('root_empty',int(i)) for i in range(len(d.root_gg))]
    return [('count_proportion' if st['kind']=='coarse' else 'area_proportion',int(i)) for i in ids]

def main():
    os.sched_setaffinity(0,{48})
    d=nf.Data(assets=True); dest=ROOT/'interpretation';dest.mkdir(exist_ok=True)
    records=[]; audit=[]; summary=[]
    keys=pd.DataFrame([dict(family_id=i,view=k[0],shape=k[1],root_state=int(k[2]),others=','.join('S'+str(t) for t in k[3]),
                           label=k[0]+' | '+k[1]+' | root S'+str(k[2])+' | '+','.join('S'+str(t) for t in k[3])) for i,k in enumerate(d.coarse_keys)])
    keys.to_parquet(dest/'coarse_dictionary.parquet',index=False)
    for name,(root,mode) in MODELS.items():
        fold_records=[]; input_files={}; maxerr=0.
        for slot,spec in enumerate(d.splits):
            here=root/'folds'/mode/original.folder(spec);sp=here/'selected_candidates.json'
            key=original.read(sp)[name]['candidate'];mp=here/'models'/(key+'.pkl');b=original.undump(mp)
            input_files[str(sp)]=original.sha(sp);input_files[str(mp)]=original.sha(mp)
            mult=1.
            if 'generators' in b['features']:
                gp=Path(b['context'])/'generators'/(b['features']['generators'][0]+'.pkl');g=original.undump(gp)
                mult=float(b['model'].coef_[0]/g['scale']);mp=Path(g['full_model_path']);b=original.undump(mp)
                input_files[str(gp)]=original.sha(gp);input_files[str(mp)]=original.sha(mp)
            offset=0; rows=np.asarray(spec['test']); tr=np.asarray(spec['train']); reconstructed=np.zeros(len(rows))
            for bank,keep in zip(b['features']['banks'],b['features']['keeps']):
                p=Path(b['context'])/'transforms'/(bank+'.pkl');st=original.undump(p);input_files[str(p)]=original.sha(p)
                raw=coarse_raw(d,st,rows) if st['kind']=='coarse' else nf.raw(d,st,rows)
                a=(raw[:,st['positions']]-st['mean'])/st['scale']
                betapc=np.zeros(len(st['within']));betapc[keep]=b['model'].coef_[offset:offset+len(keep)]*mult;offset+=len(keep)
                beta=np.zeros(len(st['positions']));j=0;pcpred=np.zeros(len(rows))
                for block in st['blocks']:
                    n=block['loadings'].shape[1];beta[block['positions']]+=block['loadings']@betapc[j:j+n]
                    pcpred+=(a[:,block['positions']]@block['loadings'])@betapc[j:j+n];j+=n
                pred=a@beta;err=float(np.max(np.abs(pred-pcpred)));maxerr=max(maxerr,err);assert err<1e-9
                reconstructed+=pred
                all_labels=labels(d,st);ll=[all_labels[int(i)] for i in st['positions']]
                contrib=a*beta
                for k,(kind,fid) in enumerate(ll):
                    fold_records.append(dict(model=name,evaluation=spec['evaluation'],slot=slot,kind=kind,family_id=fid,
                        beta_std=float(beta[k]),mean_abs_contribution=float(np.abs(contrib[:,k]).mean()),
                        heldout_n=len(rows),present_fraction=float((d.coarse[tr,fid]>0).mean()) if kind not in ['valid_fraction','root_empty'] else np.nan))
            assert offset==len(b['model'].coef_)
            audit.append(dict(model=name,slot=slot,max_reconstruction_error=maxerr))
        folds=pd.DataFrame(fold_records)
        folds.to_parquet(dest/(name+'_fold_attribution.parquet'),index=False)
        for (ev,kind,fid),q in folds.groupby(['evaluation','kind','family_id'],sort=False):
            beta=q.beta_std.to_numpy(); sign=np.sign(np.median(beta)); total=25 if ev=='development' else 5
            row=dict(model=name,evaluation=ev,kind=kind,family_id=int(fid),folds=len(q),total_folds=total,
                inclusion_fraction=len(q)/total,median_standardized_coefficient=float(np.median(beta)),
                median_abs_standardized_coefficient=float(np.median(abs(beta))),
                mean_abs_contribution=float(np.average(q.mean_abs_contribution,weights=q.heldout_n)),
                sign_consistency=float(np.mean(np.sign(beta)==sign)),direction='higher_risk' if sign>0 else 'lower_risk',
                mean_training_prevalence=float(q.present_fraction.mean()))
            if kind in ['valid_fraction','root_empty']:
                k=d.anchor['root_groups'][fid];row.update(view=k[0],shape=k[1],root_state=int(k[2]),others='',label=f'{k[0]} | {k[1]} | root S{k[2]}')
            else:row.update(keys.iloc[fid].to_dict())
            records.append(row)
        original.write(dest/(name+'_input_hashes.json'),input_files)
        print(name,'complete',maxerr,flush=True)
    table=pd.DataFrame(records)
    table.to_parquet(dest/'all_attributions.parquet',index=False)
    for name in MODELS:
        for kind in ['count_proportion','area_proportion','coverage','concentration','valid_fraction','root_empty']:
            q=table[(table.model==name)&(table.evaluation=='development')&(table.kind==kind)]
            if not len(q):continue
            src=table[(table.model==name)&(table.evaluation=='source')&(table.kind==kind)].set_index('family_id')
            q=q[(q.inclusion_fraction>=.8)&(q.sign_consistency>=.8)].sort_values('median_abs_standardized_coefficient',ascending=False).head(15).copy()
            for _,r in q.iterrows():
                sr=src.loc[r.family_id] if r.family_id in src.index else None
                rr=r.to_dict();rr.update(source_folds=int(sr.folds) if sr is not None else 0,
                    source_sign_consistency=float(sr.sign_consistency) if sr is not None else None,
                    source_same_direction=bool(sr.direction==r.direction) if sr is not None else False)
                summary.append(rr)
    top=pd.DataFrame(summary);top.to_csv(dest/'top_stable_attributions.tsv',sep='\t',index=False)
    original.write(dest/'audit.json',dict(status='passed',exact_PCA_back_projection=True,
        max_error=max(v['max_reconstruction_error'] for v in audit),models=list(MODELS),outer_models=150,
        ranking='median absolute coefficient per one training SD of raw transformed feature; >=80% inclusion and sign consistency',
        limitations=['descriptive fitted-model attribution, not C-index loss or independently significant association',
            'compositional and correlated features; coefficients are not isolated intervention effects',
            'S0-S19 are unsupervised states without validated biological names',
            'not used to screen features in the optimization'],formal_adoption=False))
    print(top.groupby(['model','kind']).head(5)[['model','kind','label','direction','sign_consistency','source_sign_consistency','source_same_direction','median_abs_standardized_coefficient']].to_string(index=False),flush=True)

if __name__=='__main__':main()
