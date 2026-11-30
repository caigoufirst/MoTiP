from repository import *
from original_numeric import decode_type
from support_audit import frozen_coarse_maps
from frozen_forward import FrozenForward

def write_representation(ds,observed):
    ff=FrozenForward(ds);rows=[];cache={}
    for key,b in ds.bundles.items():
        identity='%s/%s/slot%d'%(key[1],key[2],key[0]);exact={}
        for g in b['state'].get('groups',[]):
            for j,k in enumerate(g['keys']):exact[tri_numeric(k)]=bool(np.asarray(g['counts'])[b['training_rows'],j].sum()>0)
        used=set()
        for part in frozen_coarse_maps(ff,b['bone_path']):
            ids=part['ids'];nf=len(ids)
            for pos in part['raw_positions']:
                if part['bank']=='area':used.add(int(ids[pos]))
                elif pos<2*nf:used.add(int(ids[pos%nf]))
        for family,num in sorted(observed):
            if family=='AP_all_counts':
                matches=np.flatnonzero(ds.keys16[:9]==num)
                consumed=bool(len(matches) and any(j in b['state']['keep'] or j+9 in b['state']['keep'] for j in matches))
                supported=bool(len(matches) and ds.m['fixed_instances'][b['training_rows'],matches[0]].sum()>0)
                status='exact_AP_window_input' if consumed and supported else 'fold_no_training_support' if len(matches) and not supported else 'no_independent_coordinate'
                rows.append(dict(model_identity=identity,representation_key=family+':'+str(num),family=family,type_numeric=num,representation=status,exact_training_support=supported if len(matches) else None,coarse_used_families=[],no_new_columns=True,denominators_and_flags_remeasured=True))
                continue
            if num not in cache:
                view,states,ee=decode_type(num);v='CPU'.index(view);dy=len(states)==2;nedges=sum(e>0 for e in ee);block=v*3+(0 if dy else 2 if nedges==3 else 1)
                if dy:roots=[0,1]
                else:
                    deg=[int(ee[0]>0)+int(ee[1]>0),int(ee[0]>0)+int(ee[2]>0),int(ee[1]>0)+int(ee[2]>0)]
                    roots=[j for j in range(3) if nedges!=2 or deg[j]==2]
                ids=[ds.lut.get((block,states[j],*sorted(s for k,s in enumerate(states) if k!=j)),-1) for j in roots]
                cache[num]=set(x for x in ids if x>=0)
            coarse=sorted(cache[num]&used)
            status='exact_registered_composition_block' if exact.get(num,False) else 'fold_no_training_support' if num in exact else 'coarse_only' if coarse else 'no_independent_coordinate'
            rows.append(dict(model_identity=identity,representation_key=family+':'+str(num),family=family,type_numeric=num,representation=status,exact_training_support=exact.get(num,None),coarse_used_families=coarse,no_new_columns=True,denominators_and_flags_remeasured=True))
    save('tissue_type_representation.parquet',rows)
