"""Patient/event-stratified nested scopes, frozen before any survival fitting."""
import hashlib
from collections import Counter
import numpy as np
from sklearn.model_selection import StratifiedKFold
from scopes import scope_key

def seed_for(seed,scope):return int.from_bytes(hashlib.sha256(f'{seed}|nested|{scope}'.encode()).digest()[:4],'little')

def registry(patient_ids,events,seed=2026103001):
    ids=sorted(patient_ids);event=dict(zip(patient_ids,map(int,events)));scopes={};outer=[]
    def children(train,depth):
        train=sorted(train);key=scope_key(train)
        if key in scopes:
            assert scopes[key]['training_ids']==train
            if scopes[key]['registered_remaining_depth']>=depth:return
        counts=Counter(event[p] for p in train)
        if depth and (len(counts)!=2 or min(counts.values())<3):raise RuntimeError(f'cannot_register_event_stratified_3fold_scope:{key}:{dict(counts)}')
        record=dict(scope_id=key,training_ids=train,registered_remaining_depth=depth,event_counts=dict(counts),children=[])
        scopes[key]=record
        if depth:
            rng=seed_for(seed,key);record['split_seed']=rng
            for j,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=rng).split(train,[event[p] for p in train])):
                tr=[train[i] for i in a];va=[train[i] for i in b]
                record['children'].append(dict(fold=j,scope_id=scope_key(tr),training_ids=tr,validation_ids=va))
                children(tr,depth-1)
    count=Counter(event.values())
    if len(count)!=2 or min(count.values())<5:raise RuntimeError('cannot_register_5_outer_folds_event_counts')
    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(ids,[event[p] for p in ids])):
        train=[ids[i] for i in tr];test=[ids[i] for i in te]
        outer.append(dict(fold=fold,training_ids=train,test_ids=test,scope_id=scope_key(train)));children(train,4)
    tasks={key:set(scope['training_ids']) for key,scope in scopes.items()}
    for scope in scopes.values():
        for child in scope['children']:tasks[child['scope_id']].update(child['validation_ids'])
    for fold in outer:tasks[fold['scope_id']].update(fold['test_ids'])
    for key,patients in tasks.items():scopes[key]['measurement_patient_ids']=sorted(patients)
    seen=[p for f in outer for p in f['test_ids']];assert sorted(seen)==ids and len(set(seen))==len(ids)
    return dict(outer_folds=outer,training_scopes=scopes,seed=seed,measurement_tasks=sum(map(len,tasks.values())),
        dictionary_scopes=len(scopes),inner_scope_definition='all dictionary/candidate/transform/fit scopes, including CT generator and AP crossfit nesting',
        outer_repeats=1,outer_folds_count=5,inner_folds_count=3)
