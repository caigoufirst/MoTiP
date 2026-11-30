"""Prespecified exact-rational registered-repertoire operations and common budgets."""
from streaming import *
from functools import reduce
from math import gcd
Q=[a/b for a,b in CFG['dose']['q_rational']];QR=CFG['dose']['q_rational']
def integer_doses(n):
    z={}
    for q,(a,b) in zip(Q,QR):z.setdefault((a*n+b-1)//b,[]).append(q)
    if n<=20:
        for k in range(n+1):z.setdefault(k,[])
    return sorted(z.items())
def make_group_states(ds,slot,g):
    states={};labels=[];K=len(g['keys']);pairs=ds['pairs'][(ds['pairs'].slot==slot)&(ds['pairs'].composition==g['composition'])];pos={k.split('|')[1]:i for i,k in enumerate(g['keys'])};keypos={k:i for i,k in enumerate(g['keys'])};test=set(ds['scopes'][slot]['test'])
    def add(i,nums,den,op,k,aliases,exact=None,eligible=True,donor=-1,recipient=-1,pair='',direction='',budget='',kind='integer',G=0,j=-1,limit=0):
        nums=np.asarray(nums,dtype=np.int64);den=int(den);assert den>0 and np.all(nums>=0)
        common=reduce(gcd,[den,*map(int,nums)]);nums=nums//common;den//=common;key=(i,*map(int,nums),den)
        if key not in states:
            sid=hashlib.sha256(json.dumps([slot,g['composition'],key],separators=(',',':')).encode()).hexdigest();n0=g['counts'][i]
            states[key]=dict(state_hash=sid,slot=slot,composition=g['composition'],row_index=i,patient_id=ds['co'].patient_id.iloc[i],source_id=ds['co'].source_id.iloc[i],role='heldout' if i in test else 'training',count_numerators=nums.tolist(),count_denominator=den,counts_before=n0.astype(float).tolist(),counts_after=(nums/den).tolist(),integer_state=den==1,D_mm2=float(ds['D'][i]))
        n0=g['counts'][i];N=int(n0.sum());nd=int(n0[donor]) if donor>=0 else N;exact=aliases if exact is None else exact
        labels.append(dict(label_id=f's{slot}_{g["composition"]}_{len(labels)}',state_hash=states[key]['state_hash'],slot=slot,composition=g['composition'],row_index=i,operation=op,pair_id=pair,direction=direction,budget_scope=budget,budget_K=limit,donor_key=g['keys'][donor] if donor>=0 else '',recipient_key=g['keys'][recipient] if recipient>=0 else '',donor_position=donor,recipient_position=recipient,nominal_q_aliases=json.dumps(aliases),exact_q_aliases=json.dumps(exact),q=aliases[0] if len(aliases)==1 else np.nan,primary_q_exact=.5 in exact,actual_k=float(k),actual_donor_fraction=float(k/nd) if nd else np.nan,actual_total_fraction=float((N-nums.sum()/den)/N) if N else np.nan,actual_k_over_N_registered=float(k/N) if N else np.nan,N_registered_original_count=N,net_registered_loss_fraction=float((N-nums.sum()/den)/N) if N else np.nan,donor_original_count=nd,total_original_count=N,eligible=bool(eligible),eligibility_reason='valid' if eligible else 'no_donor' if budget=='own_donor' and nd==0 else 'no_registered_total' if N==0 else 'missing_one_or_more_common_holders',input_control_kind=kind,gcd=G,gcd_retained_steps=j,actual_q1i=float((G-j)/G) if G else np.nan))
    for i in range(len(ds['co'])):
        n=g['counts'][i].astype(np.int64);N=int(n.sum());add(i,n,1,'ZERO',0,[0.],budget='original')
        for q,(a,b) in zip(Q,QR):add(i,n*(b-a),b,'Q1_SOFT_AMOUNT',N*q,[q],eligible=N>0,budget='registered_repertoire',kind='continuous_input_control',limit=N)
        G=reduce(gcd,map(int,n));jm={}
        if G:
            for q,(a,b) in zip(Q,QR):
                numerator=(b-a)*G
                for j in {numerator//b,(numerator+b-1)//b}:
                    val=jm.setdefault(j,dict(alias=[],exact=[]));val['alias'].append(q)
                    if numerator%b==0:val['exact'].append(q)
            if G<=20:
                for j in range(G+1):jm.setdefault(j,dict(alias=[],exact=[]))
            for j,qq in sorted(jm.items(),reverse=True):add(i,(n//G)*j,1,'Q1I_INTEGER_AMOUNT',N*(G-j)/G,qq['alias'],qq['exact'],budget='gcd_exact_ratio',G=G,j=j,limit=N)
        else:add(i,n,1,'Q1I_INTEGER_AMOUNT',0,Q,[],eligible=False,budget='gcd_exact_ratio',G=0,j=0)
        for pair in pairs.itertuples():
            a=keypos[pair.forward_donor];b=keypos[pair.forward_recipient];sa=pair.forward_donor.split('|')[1];sb=pair.forward_recipient.split('|')[1]
            for direction,s,t in [('FWD',a,b),('REV',b,a)]:
                budgets=[('own_donor',int(n[s])),('same_k_min',int(min(n[s],n[t])))]
                if g['composition']=='S01_S12_S14':
                    budgets.append(('S01_TRISTATE',int(min(n[pos[x]] for x in ['CCC','CPC','C0C']))))
                    if direction=='FWD' and sa=='CCC':budgets.append(('S01_COMMON_C_ORIGIN',int(n[s])))
                else:
                    if pair.template_id.startswith('S02_CLOSE_'):
                        corners=['PCC','PCP','PPP'] if direction=='FWD' else ['0CC','0CP','0PP']
                        budgets.append(('S02_COMMON_CLOSURE_'+direction,int(min(n[pos[x]] for x in corners))))
                    for qi,corners in enumerate([['PCC','PCP','0CC','0CP'],['PCP','PPP','0CP','0PP']],1):
                        if sa in corners and sb in corners:budgets.append((f'S02_SQUARE{qi}',int(min(n[pos[x]] for x in corners))))
                for budget,limit in budgets:
                    for k,aliases in integer_doses(limit) if limit else [(0,Q)]:
                        for op in ['Q3_TRANSFER','Q3L_DONOR_LOSS','Q3G_RECIPIENT_GAIN','Q3C_MATCHED_AMOUNT']:
                            after=n.copy()
                            if op=='Q3C_MATCHED_AMOUNT':nums=n*(N-k) if N else n;den=N if N else 1
                            else:
                                if op!='Q3G_RECIPIENT_GAIN':after[s]-=k
                                if op!='Q3L_DONOR_LOSS':after[t]+=k
                                nums=after;den=1
                            add(i,nums,den,op,k,aliases,eligible=limit>0,donor=s,recipient=t,pair=pair.pair_id,direction=direction,budget=budget,kind='continuous_input_control' if op=='Q3C_MATCHED_AMOUNT' else 'integer',limit=limit)
    return pd.DataFrame(states.values()),pd.DataFrame(labels)
