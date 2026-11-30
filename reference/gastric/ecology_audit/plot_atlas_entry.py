"""Render completed descriptive atlas tables without fitting or selecting models."""
from runtime import *
pin(32);protect()
os.environ['MPLCONFIGDIR']=str(ROOT/'scratch/matplotlib')
sys.path.append('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922/vendor')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection,PatchCollection
from matplotlib.patches import Circle,Patch
import numpy as np
import pandas as pd

def main():
    out=ROOT/'results/atlas';info=read(out/'complete.json')
    assert info['status']=='complete' and not info['prediction_use']
    assert read(ROOT/'results/final_integrity_verification.json')['status']=='passed'
    cohort=pd.read_csv(out/'patient_ecotypes_and_module_R.tsv',sep='\t')
    coords=pd.read_csv(out/'representative_window_coordinates.tsv',sep='\t')
    edges=pd.read_csv(out/'representative_W_edges.tsv',sep='\t')
    modules=list(cohort.columns[3:]);names=['OTHER' if m=='OTHER' else f'M{i+1:02d}' for i,m in enumerate(modules)]
    colors=['#457b9d','#e76f51','#2a9d8f','#e9c46a','#8a5a9e','#d17a9b','#588157','#bc6c25','#7d8597'][:len(modules)]
    assert len(modules)<=len(colors) and np.allclose(cohort[modules].sum(axis=1),1)
    pd.DataFrame({'plot_label':names,'dictionary_module_key':modules,'color':colors}).to_csv(out/'module_color_legend.tsv',sep='\t',index=False)
    groups=sorted(cohort.ecotype.unique());means=cohort.groupby('ecotype')[modules].mean().loc[groups]
    fig,ax=plt.subplots(figsize=(max(7,len(groups)*1.1),5));bottom=np.zeros(len(groups))
    for name,module,color in zip(names,modules,colors):
        values=means[module].to_numpy();ax.bar(np.arange(len(groups)),values,bottom=bottom,color=color,label=name,width=.65);bottom+=values
    ax.set_xticks(np.arange(len(groups)),[f'{g}\nn={(cohort.ecotype==g).sum()}' for g in groups]);ax.set_ylim(0,1)
    ax.set_ylabel('Mean fraction of actual D area (equal patient weight)');ax.set_xlabel('Neutral descriptive ecotype')
    ax.set_title('Full-development tissue atlas: module composition');ax.legend(title='Atlas module',bbox_to_anchor=(1.01,1),loc='upper left')
    ax.spines[['top','right']].set_visible(False)
    fig.text(.02,.015,'Hard window assignments; low-coverage tissue retained. Atlas only; no OOF or independent validation.',fontsize=8)
    fig.tight_layout(rect=(0,.055,1,1))
    for suffix in ['pdf','svg','png']:fig.savefig(out/f'ecotype_module_area.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    reps=info['representatives'];ncols=2 if len(reps)==4 else min(3,len(reps));nrows=int(np.ceil(len(reps)/ncols))
    fig,axes=plt.subplots(nrows,ncols,figsize=(5.4*ncols,5.1*nrows),squeeze=False)
    for ax,rep in zip(axes.flat,reps):
        q=coords[coords.patient_id==rep['patient']].set_index('window_id');ee=edges[edges.patient_id==rep['patient']]
        xy=q[['center_x_um','center_y_um']].to_numpy()/1000
        lines=np.array([[q.loc[int(a),['center_x_um','center_y_um']].to_numpy(float)/1000,q.loc[int(b),['center_x_um','center_y_um']].to_numpy(float)/1000] for a,b in ee[['window_a','window_b']].to_numpy()])
        if len(lines):ax.add_collection(LineCollection(lines,colors='#b5b5b5',linewidths=.35,zorder=1))
        circles=[Circle(point,np.sqrt(area/np.pi)*.65/1000) for point,area in zip(xy,q.D_area_um2)]
        ax.add_collection(PatchCollection(circles,facecolors=[colors[modules.index(m)] for m in q.module],edgecolors='none',zorder=2))
        ax.set_xlim(xy[:,0].min()-.224,xy[:,0].max()+.224);ax.set_ylim(xy[:,1].min()-.224,xy[:,1].max()+.224)
        ax.invert_yaxis();ax.set_aspect('equal');ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)')
        ax.set_title(f"{rep['ecotype']} | {rep['patient']}\nNearest tissue centroid; group n={rep['members']}",fontsize=10)
    for ax in list(axes.flat)[len(reps):]:ax.set_visible(False)
    fig.legend(handles=[Patch(facecolor=c,label=n) for n,c in zip(names,colors)],loc='lower center',ncol=min(9,len(names)),bbox_to_anchor=(.5,.035),frameon=False)
    fig.text(.02,.007,'Circles encode actual D area, not tissue boundaries. Lines: exact-D window adjacency.\nPanel extents differ (axes in mm). Representatives chosen without outcomes.',fontsize=8)
    fig.suptitle('Descriptive tissue ecology: representative window graphs',fontsize=13)
    fig.tight_layout(rect=(0,.09,1,.95),h_pad=4.0,w_pad=2.5)
    for suffix in ['pdf','svg','png']:fig.savefig(out/f'representative_tissue_graphs.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    path=out/'ATLAS.md';text=path.read_text()
    if 'ecotype_module_area.pdf' not in text:
        text+='\n[生态型模块面积图](ecotype_module_area.pdf)按患者等权汇总真实D硬分配比例；[代表性组织窗口图](representative_tissue_graphs.pdf)使用绝对毫米坐标。颜色及完整模块成员键见module_color_legend.tsv；M编号仅用于这份描述性字典。\n'
        path.write_text(text)
    write(out/'plot_provenance.json',dict(status='complete',prediction_use=False,additional_hypothesis_tests=False,
        inputs={name:sha(out/name) for name in ['patient_ecotypes_and_module_R.tsv','representative_window_coordinates.tsv','representative_W_edges.tsv']},
        source_sha256=sha(ROOT/'audit/plot_atlas_entry.py'),neutral_labels=True))
    print('ATLAS_FIGURES_COMPLETE',len(groups),len(modules),len(coords),flush=True)

if __name__=='__main__':main()
