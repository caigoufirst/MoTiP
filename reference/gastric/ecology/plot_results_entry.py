"""Fixed-order paired gain plots; no ranking, selection or fitting."""
from runtime import *
pin(32);protect()
config=ROOT/'scratch/matplotlib';config.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(config)
sys.path.append('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922/vendor')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
import pandas as pd
import numpy as np

def main():
    registration=pd.read_csv(ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv',sep='\t').fillna('')
    for stage in ['PT1','PT2','PT3']:
        folder=ROOT/'results'/stage
        if not (folder/'complete.json').exists():continue
        out=folder/'paired_gain_vs_backbone'
        source_sha=sha(ROOT/'source/plot_results_entry.py')
        if out.with_suffix('.pdf').exists() and (folder/'paired_gain_plot.json').exists() and read(folder/'paired_gain_plot.json').get('plot_source_sha256')==source_sha:continue
        delta=pd.read_csv(folder/'paired_deltas.tsv',sep='\t');models=registration[registration.stage==stage]
        fig,axes=plt.subplots(1,2,figsize=(11,max(7,len(models)*.25)),sharey=True)
        for ax,ev,label in zip(axes,['development','source'],['Patient: mean of 5 pooled repeats','Source: pooled original TSS folds']):
            for i,row in enumerate(models.itertuples()):
                q=delta[(delta.model==row.model_id)&(delta.reference==row.backbone_id)&(delta.evaluation==ev)]
                if not len(q):continue
                value=q.iloc[0];color='#245b84' if row.branch=='T' else '#a5493a'
                ax.plot([value.CI_low,value.CI_high],[i,i],color=color,lw=1.2)
                ax.scatter([value.delta_C],[i],s=23,marker='o' if row.selection=='OFF_OR_ON' else 's',
                    facecolor=color if row.selection=='OFF_OR_ON' else 'white',edgecolor=color,zorder=3)
                if value.stable_gain:ax.annotate('*',(value.CI_high,i),xytext=(4,-3),textcoords='offset points',fontsize=12)
            ax.axvline(0,color='#777777',linestyle='--',lw=.8);ax.set_title(label,fontsize=10)
            ax.set_xlabel('Paired delta Uno C730 (95% conditional bootstrap CI)');ax.grid(axis='x',alpha=.15)
            ax.xaxis.set_major_locator(MaxNLocator(5));ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.spines[['top','right']].set_visible(False)
        axes[0].set_yticks(np.arange(len(models)),[r.model_id.replace('_PTE_',' / ') for r in models.itertuples()],fontsize=8)
        axes[0].invert_yaxis()
        fig.suptitle(stage+' | All registered procedures versus their own original backbone',fontsize=12)
        fig.text(.01,.005,'Fixed registration order; all negative results retained. Filled circles: OFF/ON selection; open squares: forced ON.\n* Both C intervals >0, >=4/5 patient repeats improve, and Brier730/IBS measurable and noninferior in both evaluations.\nDevelopmental shared tissue representation; no PT4 or independent confirmation.',fontsize=7)
        fig.tight_layout(rect=(0,.075,1,.97))
        for suffix in ['.pdf','.svg','.png']:fig.savefig(out.with_suffix(suffix),dpi=180,bbox_inches='tight')
        plt.close(fig)
        write(folder/'paired_gain_plot.json',dict(models=models.model_id.tolist(),order='original_registration',
            comparisons='own_original_backbone',bootstrap=2000,representation='developmental_shared_tissue_representation',
            result_sha256=sha(folder/'paired_deltas.tsv'),plot_source_sha256=source_sha))
        print('PLOT',stage,str(out.with_suffix('.pdf')),flush=True)

if __name__=='__main__':main()
