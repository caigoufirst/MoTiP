"""Conditional input probes; no claim of physical graph realizability."""
from fractions import Fraction
from functools import reduce
from math import gcd
import hashlib,itertools
import numpy as np
from algorithms.motif_primitives import decode_type

DOSES=[Fraction(0),Fraction(1,10),Fraction(1,4),Fraction(1,2),Fraction(3,4),Fraction(1)]

def legal_pair(a,b):
    _,sa,ea=decode_type(a);_,sb,eb=decode_type(b);pairs=[(0,1),(0,2),(1,2)]
    for perm in itertools.permutations(range(3)):
        if [sb[i] for i in perm]!=sa:continue
        edges=[eb[pairs.index(tuple(sorted((perm[i],perm[j]))))] for i,j in pairs]
        if sum(x!=y for x,y in zip(ea,edges))==1:return True
    return False

def doses(n):
    assert int(n)==n and n>=0;n=int(n)
    values={int((q.numerator*n+q.denominator-1)//q.denominator) for q in DOSES}
    if n<=20:values.update(range(n+1))
    return sorted(values)

def plan(measurement,groups):
    states={};aliases=[]
    for group in groups:
        keys=group['numeric_keys'];N=np.array([measurement['type_counts'].get(k,0) for k in keys],float);total=N.sum();composition=group['composition']
        assert np.all(N==N.astype(np.int64))
        def register(values,operation,**metadata):
            assert np.all(values>=0);sid=hashlib.sha256(repr((tuple(keys),tuple(values))).encode()).hexdigest()
            states.setdefault(sid,dict(state_id=sid,composition=composition,keys=keys,counts=values.tolist()))
            aliases.append(dict(state_id=sid,composition=composition,operation=operation,conditional_input_only=True,**metadata))
        if not total:
            aliases.append(dict(state_id=None,composition=composition,operation='amount',status='original_registered_repertoire_absent'));continue
        for q in DOSES:register(N*(1-float(q)),'amount_soft',q=float(q),actual_fraction=float(q),integer=False)
        g=reduce(gcd,N.astype(int));js=set(range(g+1)) if g<=20 else {0,g}
        for q in DOSES:
            value=(1-q)*g;js.update([value.numerator//value.denominator,(value.numerator+value.denominator-1)//value.denominator])
        for j in sorted(js):register(N/g*j,'amount_integer',actual_fraction=1-j/g,integer=True,exact_primary_half=(2*j==g))
        for a,b in itertools.combinations(range(len(keys)),2):
            if not legal_pair(keys[a],keys[b]):continue
            for donor,recipient in [(a,b),(b,a)]:
                if not N[donor]:
                    aliases.append(dict(state_id=None,composition=composition,operation='transfer',donor=keys[donor],recipient=keys[recipient],status='donor_absent'));continue
                for k in doses(N[donor]):
                    for operation in ['transfer','donor_loss','recipient_gain','matched_soft_loss']:
                        changed=N.copy()
                        if operation=='matched_soft_loss':changed*=1-k/total
                        else:
                            if operation in ['transfer','donor_loss']:changed[donor]-=k
                            if operation in ['transfer','recipient_gain']:changed[recipient]+=k
                        requested=[str(q) for q in DOSES if (q.numerator*int(N[donor])+q.denominator-1)//q.denominator==k]
                        register(changed,operation,donor=keys[donor],recipient=keys[recipient],k=k,actual_fraction=k/N[donor],requested_qs=requested,integer=operation!='matched_soft_loss',status='available')
            K=int(min(N[a],N[b]))
            for k in doses(K) if K else []:
                for donor,recipient in [(a,b),(b,a)]:
                    changed=N.copy();changed[donor]-=k;changed[recipient]+=k
                    register(changed,'matched_bidirectional_transfer',donor=keys[donor],recipient=keys[recipient],k=k,K=K,actual_fraction=k/K,integer=True,status='available')
        if len(keys)==6 and len(set(composition))==2:
            from collections import Counter
            from discovery import context_type
            multiplicity=Counter(composition);source=next(s for s,n in multiplicity.items() if n==2);recipient=next(s for s,n in multiplicity.items() if n==1)
            contexts={context_type(key,source,recipient):j for j,key in enumerate(keys)}
            for square in [('PCC','PCP','0CC','0CP'),('PCP','PPP','0CP','0PP')]:
                ii=[contexts[s] for s in square];K=int(min(N[ii]))
                if not K:
                    aliases.append(dict(state_id=None,composition=composition,operation='square',square=list(square),status='not_all_four_original_corners_present'));continue
                for k in doses(K):
                    for a,b,leg in [(0,2,'A_to_C'),(1,3,'B_to_D'),(0,1,'A_to_B'),(2,3,'C_to_D')]:
                        changed=N.copy();changed[ii[a]]-=k;changed[ii[b]]+=k
                        register(changed,'square',square=list(square),leg=leg,k=k,K=K,actual_fraction=k/K,integer=True,status='available')
    return dict(states=states,aliases=aliases,conditional_input_only=True,physical_edit=False,doses=[str(q) for q in DOSES],responses_used=False)

def apply(measurement,state):
    changed=dict(measurement);counts=dict(measurement['type_counts'])
    for key,value in zip(state['keys'],state['counts']):
        if value:counts[key]=value
        else:counts.pop(key,None)
    changed['type_counts']=counts
    return changed
