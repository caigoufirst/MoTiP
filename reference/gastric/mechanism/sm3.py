"""Response-free, graph-only canonical P two-switch search. No prediction imports."""
from common import *
TYPES=['PCC','PCP','PPP','0CC','0CP','0PP']
def stable(patient,value):return hashlib.sha256(('SM1_rewire_v1|'+patient+'|'+value).encode()).hexdigest()
def pair(a,b):return tuple(sorted((int(a),int(b))))
def type6(ab,ac,bc):
    if ab not in [0,2] or not ac or not bc:return None
    return ('P' if ab==2 else '0')+''.join(sorted(['0CP'[ac],'0CP'[bc]]))
def components(ws,xy,back):
    left=set(ws);n=0
    while left:
        n+=1;todo=[left.pop()]
        while todo:
            w=todo.pop();i,j=xy[w]
            for p in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
                v=back.get(p)
                if v in left:left.remove(v);todo.append(v)
    return n
def invariant(pairdf,states,changed):
    a=pairdf.relation_code.to_numpy();b=a.copy()
    loc={(int(r.window_ordinal),int(r.a),int(r.b)):i for i,r in enumerate(pairdf.itertuples())}
    for (w,u,v),code in changed.items():
        if (w,u,v) not in loc:return False,'missing_pair_manifest'
        b[loc[(w,u,v)]]=code
    if not np.array_equal(a==1,b==1):return False,'C_changed'
    def counts(codes):
        wd=Counter();physical=defaultdict(set)
        for r,code in zip(pairdf.itertuples(),codes):
            if not code:continue
            w=int(r.window_ordinal);u=int(r.a);v=int(r.b);code=int(code);physical[(u,v)].add(code)
            for x,y in [(u,v),(v,u)]:wd[(w,x,code,states[y])]+=1
        nd=Counter();tp=Counter();ec=Counter()
        for (u,v),cs in physical.items():
            for code in list(cs)+[3]:
                ec[code]+=1;tp[(code,*sorted([states[u],states[v]]))]+=1
                for x,y in [(u,v),(v,u)]:nd[(x,code,states[y])]+=1
        return wd,nd,tp,ec
    ca=counts(a);cb=counts(b)
    for name,x,y in zip(['window_typed_degrees','physical_typed_degrees','physical_type_pairs','physical_edge_counts'],ca,cb):
        if x!=y:return False,name
    return True,'all_discrete_invariants_exact'
def validate_swap(donors,recipients,W,profiles,nodes):
    if len(set(x for e in donors for x in e))!=4:return False,'duplicate_node_or_self_loop'
    if len(set(recipients))!=2 or any(u==v for u,v in recipients):return False,'self_loop_or_duplicate_recipient'
    if any(any(c==1 for c in profiles.get(e,{}).values()) for e in donors+recipients):return False,'original_C_observation'
    if any({w for w,c in profiles[e].items() if c==2}!=set(W) for e in donors):return False,'donor_window_mismatch'
    if any(any(c!=0 for c in profiles.get(e,{}).values()) for e in recipients):return False,'recipient_existing_edge_other_window'
    for w in W:
        if not set(x for e in donors for x in e)<=set(nodes.get(w,[])):return False,'cross_window_node_absent'
        if any(profiles.get(e,{}).get(w)!=0 for e in recipients):return False,'recipient_not_observed_zero'
    return True,'eligible'
def tests():
    nodes={0:[0,1,2,3],1:[0,1,2,3]};pr={e:{0:2 if e in [(0,1),(2,3)] else 0,1:2 if e in [(0,1),(2,3)] else 0} for e in itertools.combinations(range(4),2)}
    donor=[(0,1),(2,3)];receiver=[(0,2),(1,3)];rows=[]
    for name,dd,rr,pp,expected in [('legal_P_2switch',donor,receiver,pr,True),('duplicate_node',[(0,1),(1,2)],receiver,pr,False),('self_loop',[*donor],[(0,0),(1,3)],pr,False),('cross_window_degree',donor,receiver,{**pr,(2,3):{0:2,1:0}},False),('add_over_C',donor,receiver,{**pr,(0,2):{0:1,1:0}},False),('existing_P_other_window',donor,receiver,{**pr,(0,2):{0:0,1:2}},False)]:
        ok,reason=validate_swap(dd,rr,[0,1],pp,nodes);assert ok==expected;rows.append(dict(test=name,expected=expected,observed=ok,reason=reason,passed=True))
    df=pd.DataFrame([dict(window_ordinal=w,a=a,b=b,relation_code=c) for (a,b),ps in pr.items() for w,c in ps.items()]);ed={(w,*e):0 for w in [0,1] for e in donor};ed.update({(w,*e):2 for w in [0,1] for e in receiver})
    assert invariant(df,{i:2 for i in range(4)},ed)[0]
    save(RUN/'audit/OPERATOR_TESTS.tsv',rows)
def one(r):
    start=time.process_time();pid=r['patient_id'];root=Path(r['saved_state_root'])/'00';out=RUN/'datasets/M3'/pid;out.mkdir(parents=True,exist_ok=True)
    if (out/'SUMMARY.json').exists():return read(out/'SUMMARY.json'),read(out/'SELECTED.json')
    par=frame(root/'parents.parquet');ws=frame(root/'windows.parquet');wn=frame(root/'window_nodes.parquet');df=frame(root/'all_pair_decisions.parquet');loci=frame(root/'loci.parquet',columns=['a','b','c','view','relation_code','type_numeric','windows'])
    states=dict(zip(par.parent_id,par.state));supp=dict(zip(par.parent_id,par.support_identity));nodes={int(w):g.parent_id.tolist() for w,g in wn.groupby('window_ordinal')};xy={int(z.window_ordinal):(int(z.i),int(z.j)) for z in ws.itertuples()};back={v:k for k,v in xy.items()};coarse=set(ws[ws.is_coarse].window_ordinal)
    profiles=defaultdict(dict);relations=defaultdict(dict)
    for z in df.itertuples():profiles[(int(z.a),int(z.b))][int(z.window_ordinal)]=int(z.relation_code);relations[int(z.window_ordinal)][(int(z.a),int(z.b))]=int(z.relation_code)
    groups=defaultdict(list);closed=set();base_groups=defaultdict(set)
    for w in sorted(coarse):
        ns=nodes.get(w,[]);s2=[p for p in ns if states[p]==2];s19=[p for p in ns if states[p]==19];rr=relations[w]
        for a,b in itertools.combinations(s2,2):
            for c in s19:
                t=type6(rr[pair(a,b)],rr[pair(a,c)],rr[pair(b,c)])
                if t:
                    profile=(rr[pair(a,b)],rr[pair(a,c)],rr[pair(b,c)])
                    base_groups[(pair(a,b),c,t,profile)].add(w)
                    if t[0]=='P':closed.add(pair(a,b))
    basecount=Counter()
    for (_,_,t,_),ww in base_groups.items():basecount[t]+=components(ww,xy,back)
    # Full saved union enumeration independently checks the target count source.
    saved=Counter()
    for z in loci[loci.view.eq(2)&loci.c.ge(0)].itertuples():
        ns=[z.a,z.b,z.c]
        if sorted(states[n] for n in ns)!=[2,2,19]:continue
        a,b=[n for n in ns if states[n]==2];c=next(n for n in ns if states[n]==19);w=int(z.windows[0]);rr=relations[w];t=type6(rr[pair(a,b)],rr[pair(a,c)],rr[pair(b,c)])
        if t:saved[t]+=1
    assert saved==basecount,(pid,dict(saved),dict(basecount))
    for e,ps in profiles.items():
        if states[e[0]]==states[e[1]]==2 and 2 in ps.values():groups[tuple(sorted(w for w,c in ps.items() if c==2))].append(e)
    def ecanon(e):return '|'.join(sorted(supp[x] for x in e))
    audits=[];selected=[];seen=set();timeout=False;cursor=None
    for W in sorted(groups,key=lambda x:(stable(pid,','.join(map(str,x))),x)):
        edges=sorted(groups[W],key=lambda e:(stable(pid,ecanon(e)),ecanon(e)))
        for e1,e2 in itertools.combinations(edges,2):
            ordered=[sorted(e,key=lambda x:(stable(pid,supp[x]),supp[x])) for e in [e1,e2]];(u,v),(x,y)=ordered
            ways=[[pair(u,x),pair(v,y)],[pair(u,y),pair(v,x)]];ways=sorted(ways,key=lambda ee:tuple(sorted(ecanon(e) for e in ee)))
            for recv in ways:
                cursor=dict(W=list(W),donors=[list(e1),list(e2)],recipients=[list(e) for e in recv])
                if len(audits)>=500 or len(selected)>=2:break
                if time.process_time()-start>=120:timeout=True;break
                key=json.dumps([sorted(ecanon(e) for e in [e1,e2]),sorted(ecanon(e) for e in recv),W]);cid=stable(pid,key)
                if cid in seen:continue
                seen.add(cid);rec=dict(patient_id=pid,candidate_index=len(audits)+1,candidate_id=cid,donors=json.dumps([e1,e2]),recipients=json.dumps(recv),window_set=json.dumps(W),target_changed=False,G1=False)
                ok,reason=validate_swap([e1,e2],recv,W,profiles,nodes)
                if ok and not ({e1,e2}&closed):ok=False;reason='no_closed_target_donor'
                if ok:
                    edits={(w,*e):0 for w in W for e in [e1,e2]};edits.update({(w,*e):2 for w in W for e in recv})
                    ok,reason=invariant(df,states,edits);rec['G1']=ok
                    if ok:
                        changed_keys=set();newgroups={};delta=Counter()
                        for e in [e1,e2]+recv:
                            for w in W:
                                if w not in coarse:continue
                                for c in [n for n in nodes[w] if states[n]==19]:
                                    rr=relations[w];a,b=e;old=type6(rr[e],rr[pair(a,c)],rr[pair(b,c)]);new=type6(edits[(w,*e)],rr[pair(a,c)],rr[pair(b,c)])
                                    if old==new:continue
                                    oldkey=(e,c,old,(rr[e],rr[pair(a,c)],rr[pair(b,c)]));newkey=(e,c,new,(edits[(w,*e)],rr[pair(a,c)],rr[pair(b,c)]))
                                    for t,k in [(old,oldkey),(new,newkey)]:
                                        if t:
                                            if k not in newgroups:newgroups[k]=set(base_groups.get(k,set()))
                                            changed_keys.add(k)
                                    if old:newgroups[oldkey].discard(w)
                                    if new:newgroups[newkey].add(w)
                        for k in changed_keys:delta[k[2]]+=components(newgroups[k],xy,back)-components(base_groups.get(k,set()),xy,back)
                        target_changed=any(delta.values());rec['target_changed']=target_changed;rec['target_delta']=json.dumps({t:delta[t] for t in TYPES});reason='selected' if target_changed else 'target_unchanged'
                        if target_changed:
                            s=dict(patient_id=pid,candidate_id=cid,selection_index=len(selected)+1,donors=[e1,e2],recipients=recv,windows=W,canonical_support=json.loads(key),expected_counts={t:basecount[t]+delta[t] for t in TYPES},baseline_counts={t:basecount[t] for t in TYPES},edits=[dict(window_ordinal=w,a=a,b=b,before=profiles[(a,b)][w],after=val) for (w,a,b),val in sorted(edits.items())]);selected.append(s)
                rec['reason']=reason;rec['cpu_seconds']=time.process_time()-start;audits.append(rec)
            if len(audits)>=500 or len(selected)>=2 or timeout:break
        if len(audits)>=500 or len(selected)>=2 or timeout:break
    save(out/'CANDIDATE_AUDIT.tsv',pd.DataFrame(audits,columns=['patient_id','candidate_index','candidate_id','donors','recipients','window_set','target_changed','G1','target_delta','reason','cpu_seconds']))
    js(out/'SEARCH_CURSOR.json',dict(cursor=cursor,exhausted=not timeout and len(audits)<500 and len(selected)<2,cpu_timeout=timeout,checked=len(audits)))
    js(out/'SELECTED.json',selected)
    summary=dict(patient_id=pid,source_id=r['source_id'],symbolic_checks=len(audits),donor_edges=sum(map(len,groups.values())),donor_window_groups=len(groups),closed_target_donors=len(closed),G1_pass_candidates=sum(x['G1'] for x in audits),selected_states=len(selected),cpu_seconds=time.process_time()-start,cpu_timeout=timeout,status='selected' if selected else 'no_candidate_within_budget',failure_counts=json.dumps(Counter(x['reason'] for x in audits)),baseline_target_counts=json.dumps({t:basecount[t] for t in TYPES}))
    js(out/'SUMMARY.json',summary);say('SM3_PATIENT_COMPLETE',**summary);return summary,selected
def main():
    assert (OUT/'SM2_COMPLETE.json').exists();tests()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:out=list(pool.map(one,frame(RUN/'protocol/PATIENTS_OPT4.tsv').to_dict('records')))
    summary=[x[0] for x in out];selected=[s for x in out for s in x[1]];assert len(selected)<=40;assert sum(x['symbolic_checks'] for x in summary)<=10000
    save('M3_SEARCH_SUMMARY.tsv',summary);js(RUN/'locks/REWIRE_QUERY_LOCK.json',dict(at=now(),selection_code_sha256=sha(__file__),analysis_lock_sha256=sha(RUN/'locks/ANALYSIS_LOCK.json'),selection_inputs='graph-only saved 00 state',selected=selected,immutable_after_measurement=True))
    js(OUT/'SM3_COMPLETE.json',dict(status='completed',symbolic_checks=sum(x['symbolic_checks'] for x in summary),selected_states=len(selected),new_responses_read=0))
if __name__=='__main__':main()
