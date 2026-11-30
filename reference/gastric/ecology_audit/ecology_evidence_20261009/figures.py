"""Actual D support/registered state maps and identity-mapped cached H&E only."""
from evidence import *
sys.path.insert(0,str(PROJECT/'src'))
from contextmotifsurv_v16.v16_3o.geometry_support import ParentSupport
import sqlite3
sys.path.append('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922/vendor')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import LineCollection
from PIL import Image
MODULE_COLORS=['#457b9d','#e76f51','#2a9d8f','#e9c46a']

def emit(fig,name,bottom=.08):
    fig.tight_layout(rect=(0,bottom,1,.97))
    for ext in ['png','pdf','svg']:fig.savefig(OUT/(name+'.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    assert jread(OUT/'verification.json')['status']=='passed'
    bundle=pload(OUT/'atlas_fixed_assignments.pkl');patients=bundle['patients'];leaves=bundle['leaf_keys']
    info=jread(ROOT/'results/atlas/dictionary.json');mod=pload(ROOT/'representations'/info['scope']/'ROLE_MT/modules.pkl')
    representatives=jread(OUT/'representative_regions.json');contacts=[];region_receipts=[];all_source_pixels=[]
    state_colors=plt.get_cmap('tab20')(np.arange(20));state_cmap=ListedColormap(state_colors);state_cmap.set_bad('white')
    role_colors=[]
    for key in leaves:
        s=int(key[1:3]);r=int(key[-2:]);rgb=state_colors[s,:3];role_colors.append(rgb*(.62+.19*r))
    role_cmap=ListedColormap(role_colors);role_cmap.set_bad('white')
    module_cmap=ListedColormap(MODULE_COLORS);module_cmap.set_bad('white')
    fig,axes=plt.subplots(3,3,figsize=(13.5,13.3))
    plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
    for row,rep in enumerate(representatives):
        patient=rep['patient_id'];pi=rep['patient_index'];raw=pload(ROOT/'features/patients'/patient/'raw.pkl')
        task=jread(TISSUE/'manifests/wsis'/raw['wsi']/'resolved_task.json')
        track(task['parent_patch_mapping']);track(Path(task['parent_region_dir'])/'regions.parquet')
        track(Path(task['acquisition_dir'])/'effective_core_support_global_0p5um.packbits.npy')
        support=ParentSupport(task)
        w=rep['window_id'];wi,wj=map(int,raw['window_indices'][w]);x0,y0=-224+896*wi,-224+896*wj
        box=(x0-896,y0-896,x0+1792,y0+1792)
        parent,_=support.read_window(box);valid=parent>=0
        states=np.full(parent.shape,-1,np.int16);states[valid]=raw['parent_state'][parent[valid]]
        hard=np.full(parent.shape,-1,np.int8);role=np.full(parent.shape,-1,np.int16)
        lookup={tuple(k):i for i,k in enumerate(raw['window_indices'])}
        obs=bundle['observation_roles'][pi]
        for dx in range(-1,2):
            for dy in range(-1,2):
                idx=lookup.get((wi+dx,wj+dy));sl=np.s_[(dy+1)*896:(dy+2)*896,(dx+1)*896:(dx+2)*896]
                v=valid[sl];par=parent[sl]
                if idx is None:
                    assert not v.any();continue
                hard[sl][v]=bundle['window_modules'][pi][idx]
                oi=np.flatnonzero(raw['observation_window']==idx);lut=np.full(raw['parent_count'],-1,int)
                lut[raw['observation_parent'][oi]]=obs[oi];assert (lut[par[v]]>=0).all()
                role[sl][v]=lut[par[v]]
        center=np.s_[896:1792,896:1792]
        close(valid[center].sum()*.25,rep['D_area_um2'],'representative_exact_D_area',tol=0)
        ca=np.bincount(role[center][valid[center]],minlength=len(leaves))*.25
        close(ca/ca.sum(),rep['role_composition'],'representative_role_area',tol=1e-12)
        c=sqlite3.connect('file:'+str(track(Path(task['output_dir'])/'graph.sqlite'))+'?mode=ro&immutable=1',uri=True);c.row_factory=sqlite3.Row
        rec=c.execute('SELECT window_id,x0,y0,x1,y1 FROM windows WHERE i=? AND j=?',(2*wi,2*wj)).fetchone()
        assert rec is not None and list(rec)[1:]==[x0,y0,x0+896,y0+896]
        edges=c.execute('SELECT a,b,relation,length_px,distance_sq,witness_json FROM edges WHERE window_id=?',(rec['window_id'],)).fetchall();c.close()
        oi=np.flatnonzero(raw['observation_window']==w);role_parent={int(raw['observation_parent'][j]):int(obs[j]) for j in oi}
        lines=[]
        for edge in edges:
            a,b=role_parent[edge['a']],role_parent[edge['b']]
            contacts.append(dict(module_region=rep['module'],patient_id=patient,window_id=w,parent_a=edge['a'],parent_b=edge['b'],
                leaf_a=leaves[a],leaf_b=leaves[b],same_atlas_module=mod['leaf_to_module'][a]==mod['leaf_to_module'][b],
                relation=edge['relation'],contact_length_um=edge['length_px']*.5 if edge['relation']=='C' else np.nan,
                separation_um=np.sqrt(edge['distance_sq'])*.5,source='original complete parent graph; no reconstructed edges'))
            if edge['relation']=='C':
                seg=np.asarray(json.loads(edge['witness_json'])['segments_px']).reshape(-1,2,2)*.5
                close(np.abs(seg[:,1]-seg[:,0]).sum(),edge['length_px']*.5,'contact_segment_length',tol=1e-12)
                lines.extend(seg)
        extent=[box[0]*.5,box[2]*.5,box[3]*.5,box[1]*.5];central=[x0*.5,(x0+896)*.5,(y0+896)*.5,y0*.5]
        axes[row,0].imshow(np.ma.masked_less(states,0),cmap=state_cmap,vmin=0,vmax=19,extent=extent,interpolation='nearest')
        axes[row,0].add_patch(Rectangle((x0*.5,y0*.5),448,448,fill=False,color='black',lw=1.4))
        axes[row,0].set_title(f"{rep['module']} | {patient}\nS states in 1344 um context",fontsize=10)
        axes[row,1].imshow(np.ma.masked_less(role[center],0),cmap=role_cmap,vmin=0,vmax=len(leaves)-1,extent=central,interpolation='nearest')
        axes[row,1].add_collection(LineCollection(lines,colors='black',linewidths=.8))
        for j in np.flatnonzero(ca):
            yy,xx=np.nonzero(role[center]==j)
            axes[row,1].text(x0*.5+(xx.mean()+.5)*.5,y0*.5+(yy.mean()+.5)*.5,leaves[j].replace(':','\n'),
                ha='center',va='center',fontsize=7,bbox={'facecolor':'white','alpha':.78,'edgecolor':'none','pad':1})
        axes[row,1].set_title(f"448 um: frozen roles + exact C boundaries\nD coverage {rep['coverage']:.1%}; black = C contact",fontsize=10)
        axes[row,2].imshow(np.ma.masked_less(hard,0),cmap=module_cmap,vmin=0,vmax=3,extent=extent,interpolation='nearest')
        axes[row,2].add_patch(Rectangle((x0*.5,y0*.5),448,448,fill=False,color='black',lw=1.4))
        for k in [1,2]:
            axes[row,2].axvline((box[0]+896*k)*.5,color='#666',lw=.4,alpha=.5)
            axes[row,2].axhline((box[1]+896*k)*.5,color='#666',lw=.4,alpha=.5)
        axes[row,2].set_title('Hard module territory on actual D\nEach nonoverlapping 448 um window',fontsize=10)
        for ax in axes[row]:
            ax.set_xlabel('x (um)');ax.set_ylabel('y (um)');ax.set_aspect('equal');ax.ticklabel_format(useOffset=False,style='plain')
            ax.tick_params(labelsize=8)
        region_receipts.append(dict(module=rep['module'],patient_id=patient,wsi_id=raw['wsi'],window_id=w,
            central_bounds_um=central,context_bounds_um=extent,exact_D_area_um2=rep['D_area_um2'],
            C_edges=sum(e['relation']=='C' for e in edges),P_edges=sum(e['relation']=='P' for e in edges),
            source_wsi_path=jread(Path(task['acquisition_dir'])/'acquisition_summary.json')['header']['path']))
        stamp('region_rendered',module=rep['module'],patient=patient)
        del support,parent,states,role,hard
    fig.suptitle('Representative measured tissue regions: fixed atlas modules',fontsize=15)
    fig.legend(handles=[Patch(color=c,label=m) for c,m in zip(MODULE_COLORS,['M01','M02','M03','OTHER'])],
        loc='lower center',bbox_to_anchor=(.5,.045),ncol=4,frameon=False)
    fig.text(.02,.008,'Measured D support and frozen tissue states; state resolution 112 um, D support resolution 0.5 um. White = outside D.\nThese are computational state/role maps. Representatives were chosen by composition distance, without outcomes; histology semantics await review.',fontsize=9)
    emit(fig,'representative_module_regions',bottom=.10)
    save('representative_region_contacts',contacts);write(OUT/'representative_region_receipts.json',region_receipts)

    # Re-map the old image cache through CURRENT patch IDs, never old panel labels.
    base=PROJECT/'results/v16_2e_expansion_pca_panel_v1/pathology_panel'
    panel=pd.read_csv(track(base/'panel_unblinding_key.tsv'),sep='\t')
    review=jread(base/'panel_summary.json')
    eligible=panel[panel.patient_id.isin(patients)&panel.image_available].sort_values('panel_id')
    mapped=[];rejected=[];patient_cache={}
    for row in eligible.itertuples():
        if row.patient_id not in patient_cache:
            pi=patients.index(row.patient_id);raw=pload(ROOT/'features/patients'/row.patient_id/'raw.pkl')
            task=jread(TISSUE/'manifests/wsis'/raw['wsi']/'resolved_task.json')
            frame=pd.read_parquet(track(task['parent_patch_mapping'])).set_index('patch_id')
            patient_cache[row.patient_id]=(pi,raw,task,frame)
        pi,raw,task,frame=patient_cache[row.patient_id]
        if row.patch_id not in frame.index:
            rejected.append(dict(panel_id=row.panel_id,reason='absent_current_qualified_parent_mapping'));continue
        patch=frame.loc[row.patch_id];ij=np.floor((np.array([row.center_x_um,row.center_y_um])+112)/448).astype(int)
        ix=np.flatnonzero(np.all(raw['window_indices']==ij,axis=1));assert len(ix)==1
        w=int(ix[0]);ob=np.flatnonzero((raw['observation_window']==w)&(raw['observation_parent']==patch.region_id));assert len(ob)==1
        leaf=int(bundle['observation_roles'][pi][ob[0]]);assert int(leaves[leaf][1:3])==int(patch.final_global_state)
        img=track(base/'source_cores'/(row.panel_id+'.png'));assert sha(img)==row.source_core_sha256
        mapped.append(dict(panel_id=row.panel_id,patient_id=row.patient_id,patch_id=row.patch_id,window_id=w,
            current_state=f'S{int(patch.final_global_state):02d}',current_role=leaves[leaf],
            role_member_module=bundle['module_names'][mod['leaf_to_module'][leaf]],
            window_hard_module=bundle['module_names'][bundle['window_modules'][pi][w]],image_path=str(img),
            source_image_sha256=row.source_core_sha256,physical_core_um=112,review_status=review['manual_review_status']))
    mapped_df=save('mapped_cached_HE',mapped);save('unmapped_cached_HE',rejected)
    fig,axes=plt.subplots(3,2,figsize=(8.4,11.5));chosen=[]
    for i,name in enumerate(['M01','M02','M03']):
        q=mapped_df[mapped_df.role_member_module==name].sort_values('panel_id').head(2)
        for j in range(2):
            ax=axes[i,j]
            if j>=len(q):
                ax.text(.5,.5,f'{name}\nNo mapped cached H&E in this slot',ha='center',va='center',transform=ax.transAxes);ax.axis('off');continue
            r=q.iloc[j];im=Image.open(r.image_path);ax.imshow(im,extent=(0,112,112,0))
            ax.plot([6,26],[105,105],lw=3,color='black');ax.text(16,99,'20 um',ha='center',fontsize=8,color='black',bbox={'facecolor':'white','alpha':.7,'edgecolor':'none','pad':1})
            ax.set_title(f"{name} member | {r.current_role} | {r.panel_id}\n{r.patient_id}; window territory {r.window_hard_module}",fontsize=9)
            ax.set_xticks([]);ax.set_yticks([]);chosen.append(r.to_dict())
    fig.suptitle('Existing real H&E cache: mapped examples, pathology review pending',fontsize=12)
    fig.text(.02,.01,'112 um cached cores, selected by neutral panel ID within each current atlas module.\nOnly current-cohort patch-ID matches are used; old panel state labels are discarded.\nThese sparse cached examples are not the representative 448 um regions and are not a representative histology survey.',fontsize=9)
    emit(fig,'cached_HE_examples',bottom=.1)
    write(OUT/'HE_cache_evidence.json',dict(original_panel_images=review['real_HE_image_count'],original_panel_slots=review['fixed_slot_count'],
        original_panel_reviewers=review['reviewer_count'],pathology_validation_complete=review['pathology_validation_complete'],
        eligible_current_cohort_images=len(eligible),mapped_images=len(mapped),mapped_by_module=mapped_df.role_member_module.value_counts().to_dict(),
        selected=chosen,original_WSI_paths_available={r['source_wsi_path']:Path(r['source_wsi_path']).is_file() for r in region_receipts},
        image_generation_used=False,original_S_labels_used=False,representative_regions_have_HE=False))

    # A single member-level matrix exposes direct positive/negative spatial associations.
    C=mod['mean_correlation'];fig,ax=plt.subplots(figsize=(11.2,10.1));cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#d9d9d9')
    order=np.concatenate([np.flatnonzero(mod['leaf_to_module']==m) for m in range(3)])
    im=ax.imshow(np.ma.masked_invalid(C[np.ix_(order,order)]),cmap=cm,vmin=-.25,vmax=.25)
    ax.set_xticks(range(len(order)),[leaves[i] for i in order],rotation=90,fontsize=6.5)
    ax.set_yticks(range(len(order)),[leaves[i] for i in order],fontsize=6.5)
    for edge in np.cumsum([26,6])-.5:ax.axhline(edge,color='black',lw=1);ax.axvline(edge,color='black',lw=1)
    fig.colorbar(im,ax=ax,fraction=.035,pad=.02,label='Signed W spatial correlation (color clipped at +/- 0.25)')
    ax.set_title('Direct neighbor correlations within and between atlas modules\nMembers ordered M01 (26), M02 (6), M03 (9); gray = unmeasurable')
    fig.text(.02,.01,'Clustering used entire correlation-row profiles. Same cluster does not imply positive pairwise correlation.\nValues are descriptive means, not significance tests or evidence of biological interaction.',fontsize=9)
    emit(fig,'member_spatial_correlation',bottom=.09)
    # Module coverage across every source; no source is suppressed for low n.
    g=pd.read_csv(OUT/'atlas_module_coverage_by_source.tsv',sep='\t');src=sorted(g.source_id.unique());fig,ax=plt.subplots(figsize=(11.5,5.3));bottom=np.zeros(len(src))
    for m,color in zip(['M01','M02','M03'],MODULE_COLORS):
        q=g[g.module==m].set_index('source_id').loc[src];v=q.pooled_area_fraction.to_numpy();ax.bar(range(len(src)),v,bottom=bottom,color=color,label=m);bottom+=v
    ns=g[g.module=='M01'].set_index('source_id').loc[src].patients
    ax.set_xticks(range(len(src)),[f'{s}\nn={int(n)}' for s,n in zip(src,ns)],fontsize=8);ax.set_ylim(0,1);ax.set_ylabel('Fraction of actual D area');ax.legend(ncol=3,loc='upper right');ax.set_title('Descriptive fixed-atlas module area across all 21 sources')
    fig.text(.02,.01,'Full-development atlas applied consistently to all sources; this display is not source-held-out validation.\nSmall sources remain visible; differences in composition do not by themselves establish a source effect.',fontsize=9)
    emit(fig,'module_area_by_source',bottom=.13)
    for p,old in INPUTS.items():assert identity(p)==old,p
    write(OUT/'figure_receipt.json',dict(status='complete',figures=4,original_inputs_unchanged=len(INPUTS),
        code_sha256=sha(CODE/'figures.py'),checks=dict(CHECKS),new_fits=0,PT4_started=False,generated_HE=False))
    stamp('ECOLOGY_FIGURES_COMPLETE',mapped_HE=len(mapped),representative_regions=3)

if __name__=='__main__':main()
