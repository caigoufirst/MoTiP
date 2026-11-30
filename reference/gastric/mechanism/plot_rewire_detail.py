"""Reviewable display of observed pair relations; no edited graph is constructed."""
from common import *
from sm5 import plt,figsave,FIGURES,COLORS
import shutil
def main():
    m3=frame(RUN/'tables/T4_REWIRE_FEASIBILITY.tsv');fail=frame(OUT/'M3_REJECTION_COUNTS.tsv');src=frame(RUN/'tables/G4_ORIGINAL_REJECTED_GRAPH.tsv');pid=src.iloc[0].patient_id;pats=frame(RUN/'protocol/PATIENTS_OPT4.tsv');root=Path(pats.set_index('patient_id').loc[pid,'saved_state_root']);par=frame(root/'00/parents.parquet');sup=dict(zip(par.parent_id,par.support_identity));src['a_support_identity']=src.a.map(sup);src['b_support_identity']=src.b.map(sup);save(RUN/'tables/G4_ORIGINAL_REJECTED_GRAPH.tsv',src)
    fig,axes=plt.subplots(2,2,figsize=(13,8));ax=axes[0,0];vals=[int(m3.symbolic_checks.sum()),0,0,0];ax.bar(['Symbolic\nchecks','Discrete\npasses','Full G2\ntests','Scientific\nforwards'],vals,color=[COLORS[2],'gray','gray','gray']);ax.set_ylabel('Count');ax.set_title('Registered search; response unqueried = NA')
    for i,v in enumerate(vals):ax.text(i,v+5,str(v),ha='center')
    ax=axes[0,1];labels={'duplicate_node_or_self_loop':'Repeated endpoint / self-loop','recipient_existing_edge_other_window':'Receiver has existing edge'};ax.barh(fail.reason.map(labels),fail.candidate_checks,color=COLORS[0]);ax.set_xlabel('Candidate rejection count')
    ax=axes[1,0];ax.barh(m3.patient_id.str.replace('TCGA-',''),m3.symbolic_checks,color=COLORS[2]);ax.set_xlabel('Canonical candidates checked');ax.tick_params(axis='y',labelsize=7)
    ax=axes[1,1];nodes=sorted(set(src.a)|set(src.b));pos={n:np.array(xy) for n,xy in zip(nodes,[(0,0),(1,0),(1,1),(0,1)])}
    for r in src.itertuples():
        codes=json.loads(r.relations);p=np.array([pos[r.a],pos[r.b]]);color=COLORS[0] if r.role=='receiver_rejected' else COLORS[2] if r.role=='donor' else '#a0a0a0';ls=':' if codes==[0] else '--' if r.role=='receiver_rejected' else '-';ax.plot(p[:,0],p[:,1],color=color,lw=2.5,ls=ls);mid=p.mean(0)
        if r.role=='donor':mid=mid+np.array([-.13,.1]) if r.a==nodes[0] else mid+np.array([.13,-.1])
        ax.text(*mid,'/'.join('0CP'[i] for i in codes),ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    for n,p in pos.items():ax.scatter(*p,s=550,color='#dfaa6e',zorder=3);ax.text(*p,str(n),ha='center',va='center',zorder=4,fontsize=8)
    ax.set_title(pid+'\nObserved relation sets across all windows; topology layout');ax.text(.5,-.23,'Teal: donors   Red dashed: rejected receivers\n0 = absent; P = observed proximity',ha='center',fontsize=8);ax.set_xlim(-.2,1.2);ax.set_ylim(-.35,1.2);ax.set_aspect('equal');ax.axis('off');figsave(fig,'G4_feasibility','tables/T4_REWIRE_FEASIBILITY.tsv; results/M3_REJECTION_COUNTS.tsv; tables/G4_ORIGINAL_REJECTED_GRAPH.tsv')
    mf=frame(OUT/'FIGURE_MANIFEST.tsv');mf=mf[~mf.path.str.contains('G4_feasibility')];save('FIGURE_MANIFEST.tsv',pd.concat([mf,pd.DataFrame(FIGURES)],ignore_index=True))
    # Preserve all original M2 instance/feature changes, not only the fixed illustrations.
    for source,target in [('motif_transition_ledger.parquet','M2_ALL_MOTIF_TRANSITIONS.parquet'),('locus_reorganization_ledger.parquet','M2_ALL_LOCUS_REORGANIZATION.parquet'),('all_changed_features.parquet','M2_ALL_CHANGED_FEATURES.parquet'),('edit_mask_labels.tsv','M2_ALL_LOGICAL_SLOTS.tsv'),('edit_masks.tsv','M2_ALL_ORIGINAL_MASKS.tsv')]:shutil.copyfile(track(V113/'results'/source),RUN/'ledgers'/target)
    # Type-to-type transitions for every support-hash-fixed example.
    trans=frame(RUN/'ledgers/M2_EXAMPLES_motif_transition_ledger.parquet');save(RUN/'tables/G3_FIXED_TYPE_TRANSITIONS.tsv',trans.groupby(['patient_id','mask_id','unit','view','before_type','after_type','transition'],dropna=False,as_index=False).size())
    from sm1 import numeric
    rawpath=[];types=['PCC','PCP','PPP','0CC','0CP','0PP']
    for patient in pats.itertuples():
        raw=frame(RUN/'datasets/M1'/patient.patient_id/'RAW_MEASUREMENTS.parquet');raw=raw[raw.measurement.eq('type_counts')].set_index('coordinate');matrix=np.array([raw.loc[str(numeric('S02.S02.S19|'+t)),['r00','r10','r01','r11']].to_numpy(float) if str(numeric('S02.S02.S19|'+t)) in raw.index else np.zeros(4) for t in types]);tot=matrix.sum(0)
        for name,values in [*zip(types,matrix),('composition_total',tot)]:rawpath.append(dict(patient_id=patient.patient_id,type=name,n00=values[0],n10=values[1],n01=values[2],n11=values[3],Q_count=float(values@np.array([1,-1,-1,1])),zero_fill_authorized_by_complete_saved_enumeration=True))
    save(RUN/'tables/T2_TARGET_COUNT_PATH.tsv',rawpath)
    save(RUN/'CODE_MANIFEST.tsv',[dict(path=str(p.relative_to(RUN)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted((RUN/'code').glob('*')) if p.is_file()]);say('FIGURE_REVIEW_COMPLETE')
if __name__=='__main__':main()
