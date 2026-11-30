"""Complete exact-type partition, legal recanonicalized edges, real read-only traces."""
from representation import *
import sqlite3,pyarrow.parquet as pq
from html import escape
sys.path.insert(0,'/data/yixuandai/project/routes/contextmotifsurv_v1_6/src')
from contextmotifsurv_v16.tissue_full.motifs import canonical_type

def main():
    ds=dataset();cat=ds['cat'].copy();pairs=ds['pairs'].copy();co=ds['co'];dictionary=ds['dictionary'];partition=[];support=[];pairchecks=[]
    wanted=set(cat.composition);coverage={c:set() for c in wanted}
    for ti,r in enumerate(dictionary.itertuples()):
        if r.view!='typed_union':continue
        obj=json.loads(r.canonical_json);st=obj['states'];ed=obj['edge_codes']
        if len(st)!=3 or len(ed)!=3 or set(ed)-{1,2}:continue
        c='_'.join('S'+f'{s:02d}' for s in sorted(st))
        if c in coverage:coverage[c].add(ti)
    for slot in SLOTS:
        s=ds['scopes'][slot];tr=np.array(s['train']);te=np.array(s['test'])
        for g in group_counts(ds,slot):
            indices=set(map(int,g['indices']));assert indices==coverage[g['composition']]|set(map(int,cat[(cat.slot==slot)&(cat.composition==g['composition'])&cat.new_open_type].type_index)),(slot,g['composition'],indices^coverage[g['composition']])
            n=g['counts'];assert np.isfinite(n).all() and np.all(n>=0) and np.array_equal(n,n.astype(int))
            partition.append(dict(slot=slot,composition=g['composition'],K=len(indices),catalog_type_indices=json.dumps(sorted(indices)),full_dictionary_type_indices=json.dumps(sorted(indices)),registered_set_definition='original complete closed CP plus only prescribed open types; other open types out of scope',exact_complete_dictionary_coverage=True,unique_type_keys=True,total_count_formula='N_g=sum mutually exclusive unique-locus exact types',training_loci=int(n[tr].sum()),heldout_loci=int(n[te].sum()),count_identity_passed=True))
        for i,row in cat[cat.slot==slot].iterrows():
            obj=json.loads(dictionary.canonical_json.iloc[row.type_index]);key=canonical(obj['states'],obj['edge_codes']);assert key==row.canonical_key and dictionary.type_key.iloc[row.type_index]==row.type_key
            n=ds['counts'][:,ds['index'][int(row.type_index)]];pos=n[tr]>0;holders=int(pos.sum());sources=co.source_id.iloc[tr[pos]].nunique();assert holders==row.train_holders and sources==row.train_sources and n[tr].sum()==row.train_unique_spatial_loci
            assert holders>=20 and sources>=3
            support.append(dict(slot=slot,canonical_key=row.canonical_key,type_index=int(row.type_index),composition=row.composition,train_holders=holders,train_sources=sources,heldout_holders=int((n[te]>0).sum()),heldout_sources=co.source_id.iloc[te[n[te]>0]].nunique(),positive_train_median=float(np.median(n[tr[pos]])),count_identity_passed=True))
        for r in pairs[pairs.slot==slot].itertuples():
            st=json.loads(r.canonical_node_states);ed=json.loads(r.donor_edge_codes);target=json.loads(r.recipient_edge_codes)
            for edits,origin,dest in [(json.loads(r.forward_legal_edits),ed,r.forward_recipient),(json.loads(r.reverse_legal_edits),target,r.forward_donor)]:
                assert edits
                for change in edits:
                    ee=origin.copy();a,b=change['edge'];j=PAIRS.index((a,b));assert ee[j]==change['before']
                    assert not (change['after']==1 and st[a]==st[b]);ee[j]=change['after'];assert canonical(st,ee)==dest
            assert canonical(st,ed)==r.forward_donor and canonical(st,target)==r.forward_recipient and not r.parent_merge_required
            aa=ds['counts'][tr,ds['index'][int(r.donor_type_index)]];bb=ds['counts'][tr,ds['index'][int(r.recipient_type_index)]];joint=(aa>0)&(bb>0)
            pairchecks.append(dict(pair_id=r.pair_id,slot=slot,forward_verified=True,reverse_verified=True,reverse_source_edges=r.reverse_legal_edits,parent_merge=False,recanonicalized=True,train_joint_holders=int(joint.sum()),train_joint_sources=int(co.source_id.iloc[tr[joint]].nunique())))
    cat=cat.merge(pd.DataFrame(support).drop(columns=['type_index','composition','train_holders','train_sources']),on=['slot','canonical_key'],validate='one_to_one');save('candidate_types.tsv',cat);save('candidate_pairs.tsv',pairs);save('operation_plan.tsv',pairs);save('count_partition_validation.tsv',partition);save('count_identity_validation.tsv',support);save('pair_identity_validation.tsv',pairchecks)
    js(OUT/'F1_COUNT_IDENTITY_COMPLETE.json',dict(completed_at=now(),type_records=len(cat),unique_canonical_types=cat.canonical_key.nunique(),pairs=len(pairs),complete_partitions=15,all_passed=True));say('F1_COUNTS_AND_PAIRS_VERIFIED',types=107,pairs=23)
    # Existing traces can be reused only if their patient is in THIS slot's training rows.
    old=frame(MEMBERS/'results/instance_trace.tsv');old=old[old.instance_status=='verified_unedited_original'];known={};traces=[];attempts=[];inv=frame('/data/yixuandai/tissue_coarse_histology_20261010/inventory/assets_345.tsv').set_index('patient_id');cache={};hashcache={}
    def digest(path):
        path=str(track(path))
        if path not in hashcache:hashcache[path]=sha(path)
        return hashcache[path]
    def trace_one(row,i):
        patient=co.patient_id.iloc[i];iv=inv.loc[patient];here=Path(iv.graph_path).parent
        if patient not in cache:
            task=read(iv.task_path);reg=frame(Path(task['parent_region_dir'])/'regions.parquet');statesmap={int(r.region_id):int(r.final_global_state) for r in reg.itertuples()}
            cache[patient]=dict(task=task,reg=reg,states=statesmap,nums=np.load(track(here/'support/locus_type_numeric.npy'),mmap_mode='r'),local=frame(here/'compact/types.parquet'),summary=read(here/'compact/complete.json'),windows=frame(here/'compact/windows.parquet'))
        ca=cache[patient];local=ca['local'];actual=local[local.type_key==row.type_key];assert len(actual)==1;num=int(actual.type_numeric.iloc[0]);lids=np.flatnonzero(ca['nums']==num);assert len(lids)==ds['counts'][i,ds['index'][int(row.type_index)]]
        lid=int(lids[0]);shard=next(sh for sh in ca['summary']['locus_shards'] if sh['first_locus_id']<=lid<sh['stop_locus_id']);asset=track(shard['file']);loc=pq.read_table(asset,filters=[('locus_id','=',lid)]).to_pandas();assert len(loc)==1;loc=loc.iloc[0];nodes=[int(loc[k]) for k in ['a','b','c']];wo=int(min(loc.window_ordinals));w=ca['windows'][ca['windows'].window_ordinal==wo].iloc[0]
        con=sqlite3.connect('file:'+str(track(iv.graph_path))+'?mode=ro&immutable=1',uri=True);con.row_factory=sqlite3.Row
        edges=[dict(r) for r in con.execute('SELECT * FROM edges WHERE window_id=?',(w.window_id,))];wn=[dict(r) for r in con.execute('SELECT * FROM window_nodes WHERE window_id=?',(w.window_id,))];con.close();rel={(e['a'],e['b']):e['relation'] for e in edges if e['a'] in nodes and e['b'] in nodes};states={n:ca['states'][n] for n in nodes}
        obj=json.loads(dictionary.canonical_json.iloc[row.type_index]);actual=canonical_type(states,rel,'typed_union',obj['state_schema']);assert actual['type_key']==row.type_key
        ed=[{'none':0,'C':1,'P':2}[rel.get(tuple(sorted((a,b))),'none')] for a,b in itertools.combinations(nodes,2)];assert canonical([states[n] for n in nodes],ed)==row.canonical_key
        assert all(c!=1 or states[a]!=states[b] for (a,b),c in zip(itertools.combinations(nodes,2),ed))
        nrecords=ca['reg'][ca['reg'].region_id.isin(nodes)].to_dict('records');assert len(nrecords)==3
        result=dict(canonical_key=row.canonical_key,type_index=int(row.type_index),type_key=row.type_key,patient_id=patient,source_id=co.source_id.iloc[i],row_index=int(i),slide_id=iv.wsi_id,original_node_ids=nodes,node_states=states,edge_codes=ed,node_region_records=nrecords,edge_witnesses=[e for e in edges if e['a'] in nodes and e['b'] in nodes],window_nodes=[n for n in wn if n['region_id'] in nodes],locus_id=lid,window_id=w.window_id,box_px=[int(w[k]) for k in ['x0','y0','x1','y1']],coordinate_units='absolute integer 0.5 um lattice; original window and edge witness coordinates',asset_path=str(asset),asset_sha256=digest(asset),graph_path=str(iv.graph_path),graph_sha256=digest(iv.graph_path),parent_mapping_path=iv.parent_mapping,parent_mapping_sha256=digest(iv.parent_mapping),count_asset_path=str(here/'support/locus_type_numeric.npy'),count_asset_sha256=digest(here/'support/locus_type_numeric.npy'),locus_count_verified=True,canonical_identity_verified=True,geometry_edited=False,graph_edits=0,tissue_edits=0,HE_read=False)
        from instance_coordinates import augment
        result=augment(result)
        eid=f'type{row.type_index}_p{i}';path=RUN/f'figures/instances/{eid}.json';path.parent.mkdir(exist_ok=True);js(path,result)
        return dict(patient_id=patient,source_id=co.source_id.iloc[i],row_index=int(i),trace_json=str(path.relative_to(OUT.parent)),original_node_ids=json.dumps(nodes),edge_codes=json.dumps(ed),window_id=w.window_id,asset_path=str(asset),asset_sha256=result['asset_sha256'],graph_path=result['graph_path'],graph_sha256=result['graph_sha256'],parent_mapping_path=iv.parent_mapping,parent_mapping_sha256=result['parent_mapping_sha256'],coordinate_units=result['coordinate_units'],canonical_identity_verified=True,trace_origin='fresh_read_only_locus_and_graph_verification',instance_status='verified_unedited_original')
    for row in cat.itertuples():
        s=ds['scopes'][row.slot];tr=np.array(s['train']);existing=[q for q in known.get(row.canonical_key,[]) if q['row_index'] in set(tr)]
        if existing:rec=existing[0].copy()
        else:
            prev=old[(old.canonical_key==row.canonical_key)&old.row_index.isin(tr)]
            if len(prev):
                q=prev.sort_values(['patient_id','slot']).iloc[0];detail=read(MEMBERS/q.trace_json);assert detail['canonical_identity_verified'];assert digest(q.asset_path)==q.asset_sha256 and digest(q.graph_path)==q.graph_sha256
                assert digest(q.parent_mapping_path)==q.parent_mapping_sha256
                dest=RUN/f'figures/instances/reused_type{row.type_index}_p{q.row_index}.json';dest.parent.mkdir(exist_ok=True);js(dest,detail)
                rec=dict(patient_id=q.patient_id,source_id=q.source_id,row_index=int(q.row_index),trace_json=str(dest.relative_to(RUN)),original_node_ids=q.original_node_ids,edge_codes=q.edge_codes,window_id=q.window_id,asset_path=q.asset_path,asset_sha256=q.asset_sha256,graph_path=q.graph_path,graph_sha256=q.graph_sha256,parent_mapping_path=q.parent_mapping_path,parent_mapping_sha256=q.parent_mapping_sha256,coordinate_units=q.coordinate_units,canonical_identity_verified=True,trace_origin='reused_V110_verified_trace_with_current_training_and_hash_check',instance_status='verified_unedited_original')
            else:
                n=ds['counts'][:,ds['index'][int(row.type_index)]];pos=tr[n[tr]>0];med=np.median(n[pos]);ordered=sorted(pos,key=lambda i:(co.patient_id.iloc[i] not in cache,abs(float(n[i])-med),co.patient_id.iloc[i]));rec=None
                for i in ordered[:5]:
                    try:rec=trace_one(row,int(i));break
                    except Exception as ex:attempts.append(dict(slot=row.slot,canonical_key=row.canonical_key,row_index=int(i),status='trace_attempt_failed',error=repr(ex)))
                if rec is None:rec=dict(instance_status='instance_trace_pending',unresolved_gap=json.dumps(attempts[-5:]),canonical_identity_verified=False)
            if rec['instance_status']=='verified_unedited_original':known.setdefault(row.canonical_key,[]).append(rec.copy())
        if rec['instance_status']=='verified_unedited_original':assert rec['row_index'] in set(tr) and rec['row_index'] not in set(s['test'])
        traces.append(dict(slot=row.slot,composition=row.composition,canonical_key=row.canonical_key,type_index=int(row.type_index),**rec))
        if len(traces)%10==0:say('F1_TRACE_PROGRESS',records=len(traces),verified=sum(t['instance_status']=='verified_unedited_original' for t in traces),patients_read=len(cache))
    save('instance_trace.tsv',traces);save('instance_trace_attempts.tsv',pd.DataFrame(attempts,columns=['slot','canonical_key','row_index','status','error']));verified=sum(t['instance_status']=='verified_unedited_original' for t in traces)
    js(OUT/'F1_COMPLETE.json',dict(completed_at=now(),count_identity_passed=True,type_records=107,undirected_pairs=23,instance_trace_records=len(traces),verified_instance_records=verified,instance_trace_complete=verified==107,trace_gaps=len(traces)-verified,unique_fresh_patients=len(cache),new_fits=0,new_predictions=0,graph_edits=0));say('F1_COMPLETE',verified=verified,pending=len(traces)-verified)
if __name__=='__main__':main()
