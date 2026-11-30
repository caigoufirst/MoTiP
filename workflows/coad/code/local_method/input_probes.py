"""Registered count probes, separate from realizable graph interventions.

Local type IDs come only from the frozen training panel. Candidate pair
construction uses graph topology and state roles, never a heldout response.
Exact rational count vectors identify repeated states before prediction.
"""
from .runtime import *
single_threads()
import itertools
import math
from functools import reduce
import numpy as np
import pandas as pd
from .closure_core import canonical,encode_group,effective,transform110
from .structural_queries import pattern
from .selection_core import anchor

QR=((0,1),(1,10),(1,4),(1,2),(3,4),(1,1))
Q=tuple(a/b for a,b in QR)


def integer_doses(n):
    n=int(n);out={}
    for a,b in QR:out.setdefault((a*n+b-1)//b,[]).append(a/b)
    if n<=20:
        for k in range(n+1):out.setdefault(k,[])
    return sorted(out.items())


def decode_key(key):
    if isinstance(key,str) and '|' in key:
        s,e=key.split('|');return tuple(int(v[1:]) for v in s.split('.')),tuple('0CP'.index(c) for c in e)
    key=int(key);n=key>>60;edges=n*(n-1)//2
    return tuple((key>>(2*edges+5*(n-1-j)))&31 for j in range(n)),tuple((key>>(2*(edges-1-j)))&3 for j in range(edges))


def legal(states,edges):
    n=len(states);pairs=list(itertools.combinations(range(n),2));seen={0}
    if any(e not in (0,1,2) or (e==1 and states[a]==states[b]) for (a,b),e in zip(pairs,edges)):return False
    for _ in range(n):
        for (a,b),e in zip(pairs,edges):
            if e and (a in seen or b in seen):seen.update((a,b))
    return len(seen)==n


def canonical_key(states,edges):
    n=len(states)
    if n==3:return canonical(states,edges)
    pairs=list(itertools.combinations(range(n),2));lookup=dict(zip(pairs,edges));ss=tuple(sorted(states));best=None
    for order in itertools.permutations(range(n)):
        if tuple(states[j] for j in order)!=ss:continue
        v=0
        for a,b in pairs:v=(v<<2)|lookup[tuple(sorted((order[a],order[b])))]
        best=v if best is None else min(v,best)
    colors=0
    for s in ss:colors=(colors<<5)|s
    return (n<<60)|(colors<<(n*(n-1)))|best


def pair_catalogue(keys):
    """All represented connected one-edge substitutions; no same-state C."""
    positions={str(k):i for i,k in enumerate(keys)};pairs={}
    for i,key in enumerate(keys):
        states,edges=decode_key(key)
        if not legal(states,edges):continue
        for j,old in enumerate(edges):
            for new in (0,1,2):
                if old==new:continue
                e=list(edges);e[j]=new
                if not legal(states,e):continue
                k=positions.get(str(canonical_key(states,e)))
                if k is None or k==i:continue
                a,b=sorted((i,k));pairs.setdefault((a,b),set()).add('0CP'[min(old,new)]+'_'+'0CP'[max(old,new)])
    return [dict(donor=a,recipient=b,pair_id=object_sha([str(keys[a]),str(keys[b])]),edge_changes=sorted(v)) for (a,b),v in sorted(pairs.items())]


def common_families(keys):
    """Dynamic counterparts of the original repeated-state closure squares."""
    if not keys or not isinstance(keys[0],str):return {}
    states,_=decode_key(keys[0]);unique=set(states)
    if len(unique)==3:
        groups={};positions={k:i for i,k in enumerate(keys)}
        for edge in range(3):
            members=[]
            for value in (0,1,2):
                codes=[1,1,1];codes[edge]=value;key=canonical(states,codes)
                if key in positions:members.append(positions[key])
            if len(members)==3:groups['distinct_state_edge_'+str(edge)+'_three_backgrounds']=members
        return groups
    if len(unique)!=2:return {}
    source=next(s for s in unique if states.count(s)==2);recipient=next(s for s in unique if s!=source)
    names={pattern(*decode_key(k),source,recipient):j for j,k in enumerate(keys)};names.pop(None,None)
    groups={
        'closed_role_family':('PCC','PCP','PPP'),'open_role_family':('0CC','0CP','0PP'),
        'closure_square_contact':('PCC','PCP','0CC','0CP'),
        'closure_square_proximity':('PCP','PPP','0CP','0PP')}
    return {name:[names[k] for k in members] for name,members in groups.items() if all(k in names for k in members)}


def repertoire_states(counts,keys,*,AP=False):
    n=np.asarray(counts,np.int64);N=int(n.sum());states={};aliases=[];pairs=pair_catalogue(keys);families=common_families(keys)
    def add(nums,den,op,k,qs,*,eligible=True,donor=-1,recipient=-1,pair='',budget='',limit=0,exact=None,kind='integer'):
        nums=np.asarray(nums,np.int64);den=int(den)
        if den<=0 or np.any(nums<0):raise ValueError('Illegal rational count state')
        g=reduce(math.gcd,[den,*map(int,nums)]);nums=nums//g;den//=g
        sid=object_sha(dict(keys=list(map(str,keys)),numerators=nums,denominator=den))
        states.setdefault(sid,dict(state_id=sid,count_numerators=nums.tolist(),count_denominator=den,counts_after=(nums/den).tolist(),integer_state=den==1))
        aliases.append(dict(state_id=sid,operation=op,actual_k=float(k),nominal_q_aliases=list(qs),exact_q_aliases=list(qs if exact is None else exact),
                    eligible=bool(eligible),eligibility_reason='valid' if eligible else 'no_original_holder_at_required_budget',
                    donor=donor,recipient=recipient,pair_id=pair,budget_scope=budget,budget_K=int(limit),input_control_kind=kind,
                    original_total=N,original_donor=int(n[donor]) if donor>=0 else N,net_registered_loss=float(N-nums.sum()/den)))
    add(n,1,'ZERO',0,[0.],budget='original')
    if not AP:
        for a,b in QR:add(n*(b-a),b,'Q1_SOFT_AMOUNT',N*a/b,[a/b],eligible=N>0,budget='registered_repertoire',limit=N,kind='continuous_input_control')
    G=reduce(math.gcd,map(int,n)) if not AP else 0;jm={}
    if G:
        for a,b in QR:
            numerator=(b-a)*G
            for j in {numerator//b,(numerator+b-1)//b}:
                val=jm.setdefault(j,dict(alias=[],exact=[]));val['alias'].append(a/b)
                if numerator%b==0:val['exact'].append(a/b)
        if G<=20:
            for j in range(G+1):jm.setdefault(j,dict(alias=[],exact=[]))
        for j,qq in sorted(jm.items(),reverse=True):add((n//G)*j,1,'Q1I_INTEGER_AMOUNT',N*(G-j)/G,qq['alias'],exact=qq['exact'],budget='gcd_exact_ratio',limit=N)
    elif not AP:add(n,1,'Q1I_INTEGER_AMOUNT',0,Q,exact=[],eligible=False,budget='gcd_exact_ratio')
    if AP:
        for donor in range(len(n)):
            for k,qs in integer_doses(n[donor]):
                after=n.copy();after[donor]-=k
                add(after,1,'AP_QUANTITY',k,qs,eligible=n[donor]>0,donor=donor,budget='own_donor',limit=n[donor])
    for pair in pairs:
        a,b=pair['donor'],pair['recipient']
        if AP:
            common=math.gcd(int(n[a]),int(n[b]));joint=int(n[a]+n[b]);steps={}
            if common:
                for qa,qb in QR:
                    numerator=(qb-qa)*common
                    for j in {numerator//qb,(numerator+qb-1)//qb}:
                        v=steps.setdefault(j,dict(alias=[],exact=[]));v['alias'].append(qa/qb)
                        if numerator%qb==0:v['exact'].append(qa/qb)
                if common<=20:
                    for j in range(common+1):steps.setdefault(j,dict(alias=[],exact=[]))
                for j,v in sorted(steps.items(),reverse=True):
                    after=n.copy();after[[a,b]]=n[[a,b]]//common*j
                    add(after,1,'AP_PAIR_INTEGER_AMOUNT',joint*(common-j)/common,v['alias'],exact=v['exact'],eligible=n[a]>0 and n[b]>0,
                        donor=a,recipient=b,pair=pair['pair_id'],budget='pair_gcd_exact_ratio',limit=joint)
            else:add(n,1,'AP_PAIR_INTEGER_AMOUNT',0,Q,exact=[],eligible=False,donor=a,recipient=b,pair=pair['pair_id'],budget='pair_gcd_exact_ratio')
        for s,t in ((a,b),(b,a)):
            budgets=[('own_donor',int(n[s])),('same_k_min',int(min(n[s],n[t])))]
            budgets += [(name,int(min(n[j] for j in js))) for name,js in families.items() if s in js and t in js]
            if not AP and 'closed_role_family' in families:
                ss,_=decode_key(keys[0]);src=next(z for z in set(ss) if ss.count(z)==2);dst=next(z for z in set(ss) if z!=src)
                ns=pattern(*decode_key(keys[s]),src,dst);nt=pattern(*decode_key(keys[t]),src,dst)
                if ns and nt and ns[1:]==nt[1:] and {ns[0],nt[0]}=={'P','0'}:
                    family='closed_role_family' if ns[0]=='P' else 'open_role_family'
                    budgets.append(('common_closure_from_'+ns[0],int(min(n[j] for j in families[family]))))
            for budget,limit in budgets:
                for k,qs in integer_doses(limit):
                    for op in ('Q3_TRANSFER','Q3L_DONOR_LOSS','Q3G_RECIPIENT_GAIN',*(() if AP else ('Q3C_MATCHED_AMOUNT',))):
                        after=n.copy();den=1
                        if op=='Q3C_MATCHED_AMOUNT':after=n*(N-k) if N else n;den=N if N else 1
                        else:
                            if op!='Q3G_RECIPIENT_GAIN':after[s]-=k
                            if op!='Q3L_DONOR_LOSS':after[t]+=k
                        add(after,den,op,k,qs,eligible=limit>0,donor=s,recipient=t,pair=pair['pair_id'],budget=budget,limit=limit,kind='continuous_input_control' if op=='Q3C_MATCHED_AMOUNT' else 'integer')
    return dict(states=states,aliases=aliases,pairs=pairs,common_families=families,registered_q=Q,not_a_physical_graph_intervention=True)


def evaluate(model,baseline,summary,destination):
    from .measurement_binding import motif_arrays
    from .model_procedure import dump_pickle
    out=writable(destination);out.mkdir(parents=True,exist_ok=True)
    from .model_identity import fingerprint
    identity=dict(patient_id=baseline['patient_id'],model_id=model['model_id'],model_parameters_sha256=fingerprint(model),baseline_state_id=baseline['state_id'],
                  state_receipt=baseline['state_receipt'],model_input=model['input'],code_sha256=sha(__file__))
    rp=out/'COMPLETE.json'
    if reusable(rp,identity):return read(rp)
    if rp.exists():raise ValueError('Committed input probe changed')
    st=model['increment']['state'];beta=model['increment']['model'].coef_;raw0=baseline['motif_raw'][0]
    data=motif_arrays([summary],st['exact_keys'],[g['states'] for g in st['groups']]);beff,_=effective(st,beta)
    ledgers={};aliases=[];records=[];catalogues=[]
    groups=[('AP',st['exact_keys'],data['exact_counts'][0],None)] if st['exact_keys'] else []
    groups += [(g['composition'],g['keys'],data['triangle_counts'][tuple(g['states'])][0],g) for g in st['groups']]
    for name,keys,counts,g in groups:
        design=repertoire_states(counts,keys,AP=g is None);catalogues.append(dict(group=name,pairs=design['pairs'],common_families=design['common_families']))
        for a in design['aliases']:aliases.append(dict(patient_id=baseline['patient_id'],group=name,model_id=model['model_id'],**a))
        for sid,state in design['states'].items():
            n=np.asarray(state['counts_after'],float);raw=raw0.copy();allowed=True
            if g is None:
                orders=np.array([(int(k)>>60)-4 for k in keys]);den=data['opportunities'][0,orders]
                allowed=bool(np.all(n<=den))
                if not allowed:
                    records.append(dict(group=name,state_id=sid,status='fixed_opportunity_bound_exceeded',delta_eta=None,delta_risk730=None));continue
                raw[:len(keys)]=np.log1p(n/data['area'][0]);raw[len(keys):2*len(keys)]=np.sqrt(np.divide(n,den,out=np.zeros_like(n),where=den>0))
            else:
                amount,_,allocation=encode_group(n[None,:],data['area'],g);raw[g['a_col']]=amount[0];raw[g['x_cols']]=allocation[0]
            delta=(raw-raw0)*beff;eta=float(delta.sum())
            direct=float(((transform110(raw[None,:],st)-transform110(raw0[None,:],st))@beta)[0])
            if not np.isclose(eta,direct,atol=1e-10,rtol=1e-10):raise AssertionError('Input response ledger incomplete')
            survival=anchor(np.asarray(baseline['survival']),np.array([eta]));risk=float(1-survival[0,-1]);dr=risk-float(baseline['risk730'][0])
            ledgers[name+'|'+sid]=dict(raw_after=raw,coordinate_delta_eta=delta)
            records.append(dict(group=name,state_id=sid,status='observed',delta_eta=eta,delta_risk730=dr,risk730=risk,
                        risk730_supported=baseline['risk730_supported'],integer_state=state['integer_state'],counts_after=state['counts_after'],count_numerators=state['count_numerators'],count_denominator=state['count_denominator']))
    pd.DataFrame(aliases).to_parquet(out/'aliases.parquet',index=False);pd.DataFrame(records).to_parquet(out/'states.parquet',index=False)
    dump_pickle(out/'complete_input_ledgers.pkl',ledgers);atomic_json(out/'catalogues.json',catalogues)
    atomic_json(rp,dict(passed=True,input=identity,artifacts=[artifact(out/p) for p in ['aliases.parquet','states.parquet','complete_input_ledgers.pkl','catalogues.json']],
                at=now(),physical_graph_realizability_claimed=False,unique_conditional_states=len(records),logical_aliases=len(aliases),all_other_inputs_and_denominators_fixed=True))
    return read(rp)
