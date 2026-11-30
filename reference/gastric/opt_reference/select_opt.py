"""Select original targets and exact operations without looking at new responses."""
from portable import *
from metadata_opt import stable,lock,OLD
from fractions import Fraction
from input_support import create_ranges

def parent_ids(rec):
    t=read(rec.task_path);f=frame(Path(t['prepared_dir'])/'valid_patch_support.parquet')
    m=frame(rec.parent_mapping).set_index('patch_id').loc[f.patch_id]
    identities={int(p):hashlib.sha256('\n'.join(sorted(map(str,d.patch_id))).encode()).hexdigest() for p,d in m.reset_index().groupby('region_id')}
    return t,f,m,identities

def main():
    ds=Repository();js(RUN/'protocol/PORTABLE_DICTIONARY.json',dict(keys16=ds.keys16,model_independent=True))
    ff=fast_forward_install(FrozenForward(ds));(RUN/'inputs').mkdir(exist_ok=True);create_ranges(ds,ff)
    dev=ds.cases[ds.cases.cohort.eq('development48')];targets={'C02':[],'PCP':[],'PCC':[]};inventory=[]
    anchors=[]
    for rec in dev.itertuples():
        t,f,m,identities=parent_ids(rec);g=PatientGraph(ds,rec);patient=rec.patient_id
        byparent={int(p):d.index.astype(str).tolist() for p,d in m.groupby('region_id')}
        inventories=dict(patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,C02=0,PCP=0,PCC=0,PCP_legal_patches=0)
        clinical=ds.co.iloc[int(rec.row_index)][['age','male','stage']].to_dict()
        assert ds.co.iloc[int(rec.row_index)].patient_id==patient
        if rec.anchor_v119:
            anchors.append(dict(patient_id=patient,wsi_id=rec.wsi_id,sort_key=stable('OPT1_anchor',patient,rec.wsi_id,''),historical_row_index=int(rec.row_index)))
        # Every C02 4-node mask is an observed original window instance.
        inst=load(Path(CFG['sources']['AP_instances'])/patient/'instances.pkl');ordinals={v:k for k,v in g.ap_original_ordinals.items()}
        for ii in np.flatnonzero(inst['key']==ds.keys16[1]):
            w=ordinals[int(inst['window'][ii])];ps=g.nodes[w];mask=int(inst['mask'][ii]);ns=[int(p) for j,p in enumerate(ps) if mask>>j&1];assert len(ns)==4
            candidates=[]
            for a,b,c,d in itertools.permutations(ns):
                if [g.states[p] for p in [a,b,c,d]]!=[1,15,1,15]:continue
                matrix=g.matrices[w];pos=g.pos[w];edge=lambda x,y:int(matrix[pos[x],pos[y]])
                if [edge(a,b),edge(b,c),edge(c,d),edge(a,c),edge(b,d),edge(a,d)]==[1,1,1,2,2,0]:candidates.append((a,b,c,d))
            assert candidates,(patient,w,'original C02 pattern')
            order=min(candidates,key=lambda nodes:tuple(identities[n] for n in nodes));a,b,c,d=order
            identity='|'.join(identities[n] for n in order)+'|'+str((g.windows[w]['i'],g.windows[w]['j']))
            footprint={str(p):byparent[p] for p in order}
            over=[dict(window_ordinal=ww,a=min(b,c),b=max(b,c),before=int(old),after=2 if old==1 else int(old)) for ww,old in sorted(g.profiles[tuple(sorted((b,c)))].items())]
            targets['C02'].append(dict(task='C02',patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,nodes=list(order),states=[1,15,1,15],witness_window=w,witness_coordinates=[g.windows[w]['i'],g.windows[w]['j']],support_identity=identity,parent_supports=footprint,parent_support_identities=[identities[n] for n in order],edit_pair=sorted((b,c)),operation='bc C_to_P',all_window_operations=over,sort_key=stable('OPT3_C02',patient,rec.wsi_id,identity)))
            inventories['C02']+=1
        # PCP/PCC enumerate all spatial loci with true support. No response access.
        raw=frame(Path(t['prepared_dir'])/'valid_patch_support.parquet');xy=raw[['global_grid_row','global_grid_column']].to_numpy(int);pixels=raw.effective_support_pixels.to_numpy(np.int64);total2=int(pixels[m.final_global_state.to_numpy()==2].sum())
        cellpatch=defaultdict(list)
        for ii,(rr,cc) in enumerate(xy):cellpatch[(int(m.region_id.iloc[ii]),int((cc+1)//2),int((rr+1)//2))].append(ii)
        for p in sorted((g.here/'compact/loci').glob('*.parquet')):
            loci=frame(p,filters=[('view','=',2),('type_numeric','in',[2323216,2323215])])
            for r in loci.itertuples():
                ns=[int(r.a),int(r.b),int(r.c)];typ='PCP' if int(r.type_numeric)==2323216 else 'PCC';c19=next(p for p in ns if g.states[p]==19);twos=[p for p in ns if g.states[p]==2];assert len(twos)==2
                w=min(map(int,r.window_ordinals),key=lambda w:stable('OPT_witness',patient,rec.wsi_id,str((g.windows[w]['i'],g.windows[w]['j']))))
                pos=g.pos[w];mat=g.matrices[w]
                if typ=='PCP':a=next(p for p in twos if mat[pos[p],pos[c19]]==1);b=next(p for p in twos if p!=a)
                else:a,b=sorted(twos,key=lambda p:identities[p])
                order=(a,b,c19);identity='|'.join(identities[p] for p in order)+'|'+str(tuple(map(int,r.window_ordinals)))
                footprint={str(p):byparent[p] for p in order}
                row=dict(task=typ,patient_id=patient,wsi_id=rec.wsi_id,source_id=rec.source_id,nodes=list(order),states=[2,2,19],witness_window=w,witness_coordinates=[g.windows[w]['i'],g.windows[w]['j']],original_locus_id=int(r.locus_id),support_identity=identity,parent_supports=footprint,parent_support_identities=[identities[n] for n in order],all_locus_windows=list(map(int,r.window_ordinals)),sort_key=stable('OPT3_PCP' if typ=='PCP' else 'OPT4_PCC',patient,rec.wsi_id,identity))
                inventories[typ]+=1
                if typ=='PCP':
                    cells={(g.windows[ww]['i']+di,g.windows[ww]['j']+dj) for ww in r.window_ordinals for di,dj in [(0,0),(1,0),(0,1),(1,1)]}
                    units=sorted({ii for ci,cj in cells for ii in cellpatch.get((a,ci,cj),[]) if int(pixels[ii])*40<=total2})
                    if not units:continue
                    chosen=min(units,key=lambda i:stable('OPT3_PCP_patch',patient,rec.wsi_id,raw.patch_id.iloc[i]));inventories['PCP_legal_patches']+=len(units)
                    row.update(patch_index=int(chosen),patch_id=str(raw.patch_id.iloc[chosen]),patch_pixels=int(pixels[chosen]),original_S02_pixels=total2,operation='fixed_role_patch_S02_to_S19',role_footprint_patch_ids=raw.patch_id.iloc[units].astype(str).tolist())
                else:
                    ops={}
                    for label,pair,before,after in [('X',tuple(sorted((a,b))),2,0),('Z',tuple(sorted((b,c19))),1,2)]:
                        ops[label]=[dict(window_ordinal=ww,a=pair[0],b=pair[1],before=int(old),after=after if old==before else int(old)) for ww,old in sorted(g.profiles[pair].items())]
                    row.update(operation_X='ab original_P_to_0',operation_Z='bc original_C_to_P',operations=ops)
                targets[typ].append(row)
        inventory.append(inventories);say('TARGET_INVENTORY',**inventories)
        del g
    save('OPT0_TARGET_INVENTORY.tsv',inventory)
    selected={}
    for typ,cap in [('C02',10),('PCP',10),('PCC',20)]:
        # Exactly one fixed instance per patient, then the same canonical hash ordering over patients.
        first={}
        for row in sorted(targets[typ],key=lambda r:r['sort_key']):first.setdefault(row['patient_id'],row)
        selected[typ]=sorted(first.values(),key=lambda r:r['sort_key'])[:cap]
    lock('ORIGINAL_TARGET_SELECTION_LOCK.json',dict(targets=selected,anchors=sorted(anchors,key=lambda r:r['sort_key']),code_hashes={p.name:sha(p) for p in (RUN/'code').glob('*.py')},patient_caps=dict(C02=10,PCP=10,PCC=20),selection_response_free=True))
    js(OUT/'TARGET_SELECTION_COMPLETE.json',dict(status='completed',selected={k:len(v) for k,v in selected.items()},original_legal_targets={k:len(v) for k,v in targets.items()},new_forward_calls=0))
    say('TARGET_SELECTION_COMPLETE',selected={k:len(v) for k,v in selected.items()})

if __name__=='__main__':main()
