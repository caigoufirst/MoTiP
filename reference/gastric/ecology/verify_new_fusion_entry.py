"""Cold new-layer fits before/after outer-heldout outcome perturbation."""
from runtime import *
pin(32);protect()
import copy
import learning
from learning import e,np,Scope,Learner

def main():
    original_root=ROOT;d=e.load_data();slot=0
    assert (ROOT/'predictions/PT1/r0_f0/complete.json').exists()
    expected=__import__('pandas').read_parquet(ROOT/'predictions/PT1/r0_f0/predictions.parquet')
    all_results=[]
    for attempt in [0,1]:
        data=copy.copy(d);data.y=d.y.copy()
        rows=np.asarray(d.splits[slot]['test'])
        if attempt:
            data.y['time'][rows]+=1234.17;data.y['event'][rows]=~data.y['event'][rows]
        local=ROOT/'scratch'/('cold_fusion_invariance_'+str(attempt));local.mkdir(parents=True,exist_ok=True)
        if not (local/'source').exists():(local/'source').symlink_to(ROOT/'source',target_is_directory=True)
        learning.ROOT=local
        learner=Learner(data);scope=Scope.outer(data,slot);result={}
        for kind in ['T','CT']:
            for suffix,blocks in [('CTRL',['CTRL']),('MEM0_RDS',['MEM0_R','MEM0_D','MEM0_SPACE'])]:
                q=learner.procedure(scope,kind,blocks);name=kind+'_PTE_'+suffix
                for selection,postfix in [('main',''),('on','_ON')]:
                    prediction=q[selection+'_survival'];old=expected[expected.model==name+postfix].set_index('row_index').loc[rows,[f'survival_{j}' for j in range(12)]].to_numpy()
                    assert np.allclose(prediction,old,rtol=0,atol=1e-10)
                    result[name+postfix]=dict(prediction=prediction,choice=q[selection])
                candidates=learner.fusion_candidates(scope,kind,blocks)
                assert np.array_equal(candidates['survival']['OFF'],learner.bone(scope,kind)['survival'])
                learner.prune()
                print('COLD_VERIFIED',attempt,kind,suffix,flush=True)
        all_results.append(result)
    errors=[]
    for name in all_results[0]:
        a,b=all_results[0][name],all_results[1][name]
        assert a['choice']==b['choice'] and np.array_equal(a['prediction'],b['prediction'])
        errors.append(dict(model=name,max_absolute_prediction_difference=float(np.max(abs(a['prediction']-b['prediction']))),selection_identical=True))
    write(original_root/'results/new_fusion_invariance.json',dict(status='passed',slot=slot,checks=errors,
        new_layers_cold_fit=True,original_backbone_compatible_caches=True,outer_heldout_outcomes_perturbed=True,
        OFF_exact_current_backbone=True,main_and_ON_share_fits=True))
    print('NEW_FUSION_INVARIANCE_PASSED',flush=True)

if __name__=='__main__':main()
