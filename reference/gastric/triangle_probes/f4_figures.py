"""Standalone scientific figures; SVG/PDF/PNG, complete locked target set."""
from representation import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
COL={'CT':'#126782','T':'#a74a24'};manifest=[]
def finish(fig,name,title):
    fig.suptitle(title,fontsize=14,fontweight='bold');fig.tight_layout(rect=(0,0,1,.965))
    for ext in ['svg','pdf','png']:
        p=RUN/f'figures/{name}.{ext}';fig.savefig(p,dpi=170,bbox_inches='tight');manifest.append(dict(figure=name,title=title,format=ext,path=str(p.relative_to(RUN)),sha256=sha(p)))
    plt.close(fig)
def forest(ax,z,labels,title,color='#126782'):
    z=z.reset_index(drop=True);y=np.arange(len(z));mean=z.delta_risk730_pp_mean.to_numpy();lo=z.risk_pp_patient_mean_ci_low.to_numpy();hi=z.risk_pp_patient_mean_ci_high.to_numpy()
    ax.hlines(y,lo,hi,color=color,alpha=.65);ax.scatter(mean,y,color=color,s=20,zorder=3);ax.axvline(0,color='#888',lw=.7);ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Mean risk730 change (percentage points); patient 95% CI');ax.grid(axis='x',alpha=.15)
def main():
    ds=dataset();p=frame(OUT/'pair_evidence.tsv');p=p[(p.role=='heldout')&(p.subset=='all_valid')&(p.representation=='CLOSURE_FULL111')&(p.operation=='Q3_TRANSFER')];c=frame(OUT/'context_evidence.tsv');c=c[(c.role=='heldout')&(c.subset=='all_valid')&(c.representation=='CLOSURE_FULL111')];cat=ds['cat'];trace=frame(OUT/'instance_trace.tsv');active=cat[cat.experimental_state].sort_values('canonical_key').drop_duplicates('canonical_key')
    fig=plt.figure(figsize=(15,9));gs=fig.add_gridspec(3,9,height_ratios=[1.1,1.25,1.25])
    for j,r in enumerate(active.itertuples()):
        ax=fig.add_subplot(gs[0,j]);st=json.loads(r.canonical_node_states);ed=json.loads(r.edge_codes);xy=np.array([[0,0],[1,0],[.5,.85]])
        for (a,b),e in zip(PAIRS,ed):ax.plot(xy[[a,b],0],xy[[a,b],1],color='#126782' if e==1 else '#b9692e' if e==2 else '#bbb',lw=2 if e else 1,ls='-' if e==1 else '--' if e==2 else ':')
        ax.scatter(xy[:,0],xy[:,1],s=280,c='#eef3f4',edgecolors='#324c56',zorder=3)
        for (x,y),s in zip(xy,st):ax.text(x,y,f'S{s:02}',ha='center',va='center',fontsize=8,zorder=4)
        ax.set_title(r.canonical_key.split('|')[1]);ax.set_xlim(-.25,1.25);ax.set_ylim(-.25,1.12);ax.set_aspect('equal');ax.axis('off')
    opens=cat[cat.new_open_type].drop_duplicates('canonical_key').sort_values('canonical_key')
    for j,r in enumerate(opens.itertuples()):
        ax=fig.add_subplot(gs[1:,2*j:2*j+2]);tr=trace[(trace.slot==r.slot)&(trace.canonical_key==r.canonical_key)].iloc[0];x=read(RUN/tr.trace_json);box=x['box_px'];xmin,ymin,xmax,ymax=box
        for e in x['edge_witnesses']:
            w=json.loads(e['witness_json'])
            if e['relation']=='C':
                for line in w['segments_px']:ax.plot([line[0],line[2]],[line[1],line[3]],color='#126782',lw=2)
            else:
                ep=np.asarray(w['endpoints_px']).reshape(2,2)
                ax.plot(ep[:,0],ep[:,1],color='#b9692e',ls='--',lw=2);ax.scatter(ep[:,0],ep[:,1],c='#b9692e',s=22,marker='x')
                if w.get('point_touch'):ax.annotate('P: point-touch',ep[0],xytext=(4,4),textcoords='offset points',fontsize=7)
        ax.set_xlim(xmin,xmax);ax.set_ylim(ymax,ymin);ax.set_aspect('equal');ax.tick_params(axis='x',rotation=55,labelsize=7);ax.set_title(r.canonical_key+'\n'+tr.patient_id,fontsize=9);ax.set_xlabel('Original absolute pixel coordinates\nContact boundaries / P endpoint pairs\nOriginal window; 0.5 um lattice',fontsize=8)
        nodes='; '.join(f'{n}:S{s:02}' for n,s in x['node_states'].items());ax.text(.02,.98,nodes,transform=ax.transAxes,fontsize=7,va='top',wrap=True)
    ax=fig.add_subplot(gs[1:,8]);ax.axis('off');ax.text(0,1,'C: contact\nP: noncontact proximity\n0: no C/P edge\n\nTop: canonical diagrams\nBottom: actual graph witnesses\n(not tissue renderings)\n\nAll 107 fold-type records\nhave verified training traces.\n9 new open fold records\nreuse 4 actual type identities.\n\nNo graph or tissue edits.',va='top')
    finish(fig,'F4_01_structures_instances','Registered structures and original, unedited training-instance witnesses')
    fig,axs=plt.subplots(1,2,figsize=(15,10),sharey=False)
    for ax,bg in zip(axs,['CT','T']):
        z=p[(p.background==bg)&(p.budget_scope=='S01_TRISTATE')].sort_values(['slot','template_id','direction']);labels=[f's{r.slot} {r.donor_key.split("|")[1]}>{r.recipient_key.split("|")[1]}  n={r.n_patients},src={r.n_sources}' for r in z.itertuples()];forest(ax,z,labels,bg+' | common three-state holders; identical k',COL[bg])
    finish(fig,'F4_02_three_state','S01/S12/S14 C-P-0: both directions, common population and common budget q=0.5')
    fig,axs=plt.subplots(2,3,figsize=(18,10))
    for row,bg in enumerate(['CT','T']):
        for col,direction in enumerate(['FWD','REV']):
            z=p[(p.background==bg)&(p.budget_scope=='S02_COMMON_CLOSURE_'+direction)].sort_values(['slot','template_id']);labels=[f's{r.slot} {r.donor_key.split("|")[1]}>{r.recipient_key.split("|")[1]} n={r.n_patients},src={r.n_sources}' for r in z.itertuples()];forest(axs[row,col],z,labels,bg+' closure '+direction+' | common 3 holders',COL[bg])
        z=c[(c.background==bg)&c.contrast.str.contains('S02_SQUARE')].sort_values(['slot','contrast']);forest(axs[row,2],z,[f's{r.slot} square{1 if "1" in r.contrast else 2} n={r.n_patients},src={r.n_sources}' for r in z.itertuples()],bg+' | common four-corner context contrast',COL[bg])
    finish(fig,'F4_03_closure_context','S02/S02/S19 specified edge and four-corner background dependence; q=0.5')
    allp=frame(OUT/'pair_evidence.tsv');a=allp[(allp.role=='heldout')&(allp.subset=='all_valid')&(allp.representation=='CLOSURE_FULL111')&(allp.background=='CT')&(allp.direction=='FWD')&(allp.budget_scope=='own_donor')];pairorder=ds['pairs'].pair_id.tolist();ops=['Q3_TRANSFER','Q3L_DONOR_LOSS','Q3G_RECIPIENT_GAIN','Q3C_MATCHED_AMOUNT'];fig,axs=plt.subplots(1,2,figsize=(13,10))
    lim=max(a.L_amount_mean.abs().max(),a.L_allocation_mean.abs().max());lim=max(lim,1e-10)
    for ax,col,title in zip(axs,['L_amount_mean','L_allocation_mean'],['Amount component','Allocation component']):
        mat=a.pivot(index='pair_id',columns='operation',values=col).reindex(index=pairorder,columns=ops);im=ax.imshow(mat,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto');ax.set_yticks(range(len(pairorder)),[f's{r.slot} {r.forward_donor.split("|")[1]}>{r.forward_recipient.split("|")[1]}' for r in ds['pairs'].itertuples()]);ax.set_xticks(range(4),['transfer','donor loss','recipient gain','matched soft loss'],rotation=35,ha='right');ax.set_title(title+' (eta)');fig.colorbar(im,ax=ax,fraction=.04)
    finish(fig,'F4_04_ledger','Every locked pair: quantity/allocation ledger, CT FULL, own-donor q=0.5')
    d=frame(OUT/'dose_response_summary.tsv');d=d[(d.role=='heldout')&(d.representation=='CLOSURE_FULL111')&(d.operation=='Q1_SOFT_AMOUNT')];fig,axs=plt.subplots(1,5,figsize=(18,4))
    for ax,(slot,comp) in zip(axs,[(s,c) for s in SLOTS for c in CFG['selection']['target_compositions_by_slot'][str(s)]]):
        for bg in BG:
            z=d[(d.slot==slot)&(d.composition==comp)&(d.background==bg)].sort_values('q');ax.plot(z.q,z.mean_delta_risk730_pp,'o-',label=f'{bg} n={int(z.n_eligible.max())}',color=COL[bg])
        ax.axhline(0,color='#888',lw=.7);ax.set_title(f's{slot} {comp}\nregistered repertoire only');ax.set_xlabel('q: proportional registered count loss');ax.legend(fontsize=8);ax.grid(alpha=.15)
    axs[0].set_ylabel('Mean risk730 change (pp)');finish(fig,'F4_05_dose','Prespecified continuous quantity controls; exact integer anchors remain separate tables')
    fig,axs=plt.subplots(1,3,figsize=(17,9));aq=frame(OUT/'A_paired_comparisons.tsv');aq=aq[(aq.right_representation=='TARGET_TOTAL111')&(aq.resampling=='patient')]
    for j,r in enumerate(aq.itertuples()):axs[0].plot([r.ci_low,r.ci_high],[j,j],color=COL[r.background]);axs[0].scatter([r.point_difference],[j],color=COL[r.background])
    axs[0].set_yticks(range(len(aq)),aq.background+' '+aq.metric);axs[0].axvline(0,color='#888');axs[0].set_title('A: FULL minus TOTAL\n185 heldout; fixed weights; patient CI');axs[0].set_xlabel('Metric difference (C higher; Brier/IBS lower)')
    for col,bg in enumerate(BG,1):
        a=allp[(allp.role=='heldout')&(allp.representation=='CLOSURE_FULL111')&(allp.background==bg)&(allp.operation=='Q3_TRANSFER')&(allp.direction=='FWD')&(allp.budget_scope=='own_donor')];b=a.pivot(index='pair_id',columns='subset',values='n_patients').reindex(pairorder);fraction=b.within_training_range/b.all_valid.replace(0,np.nan);axs[col].barh(range(len(b)),fraction,color=COL[bg]);axs[col].set_xlim(0,1);axs[col].set_yticks(range(len(b)),[q.replace('S02_','').replace('S01_','') for q in pairorder]);axs[col].invert_yaxis();axs[col].set_title(bg+' | fraction inside all training marginals');axs[col].set_xlabel('All eligible primary states retained; no clipping')
    finish(fig,'F4_06_quality_range','Predictive quality and training-marginal-range sensitivity')
    w=p[(p.direction=='FWD')&(p.budget_scope=='own_donor')].copy();w['scope']=w.slot.astype(str)+' '+w.background;mat=w.pivot(index='template_id',columns='scope',values='effective_weight_difference');fig,ax=plt.subplots(figsize=(10,6));lim=np.nanmax(abs(mat.to_numpy()));im=ax.imshow(np.ma.masked_invalid(mat.to_numpy()),cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto');ax.set_xticks(range(len(mat.columns)),mat.columns);ax.set_yticks(range(len(mat)),mat.index);ax.set_title('Frozen weight differences b_recipient - b_donor\nGrey cells are unmeasured folds; no zero filling');im.cmap.set_bad('#ddd');fig.colorbar(im,ax=ax,label='Effective coefficient contrast');finish(fig,'F4_07_fold_background','All 10 locked pair templates across selected folds and CT/T')
    save('figure_manifest.tsv',manifest);js(OUT/'F4_COMPLETE.json',dict(completed_at=now(),analysis=read(OUT/'F4_ANALYSIS_COMPLETE.json'),figure_groups=7,figure_files=len(manifest),formats=['svg','pdf','png'],new_fits=0,new_predictions=0));say('F4_FIGURES_COMPLETE',groups=7)
if __name__=='__main__':main()
