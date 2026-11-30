import os
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'provenance/matplotlib')
import followup as f
from followup import pd,np,ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    f.pin(56)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.5),sharex=True,constrained_layout=True)
    labels=['A: Expanded selection','A: New range only','B: Top-two average','B: Near-best average']
    suffixes=['A_SELECT','A_NEW','B_TOP2','B_NEAR']
    for i,kind in enumerate(['T','CT']):
        for j,ev in enumerate(['development','source']):
            q=pd.read_csv(ROOT/'results/combined'/ev/'paired_deltas.tsv',sep='\t').set_index('comparison')
            rows=q.loc[[kind+'_'+s+'-'+f.ANCHORS[kind] for s in suffixes]]
            ax=axes[i,j]; y=np.arange(4)
            ax.axvline(0,color='#687585',lw=1,ls='--')
            ax.errorbar(rows.delta_C,y,xerr=np.vstack([rows.delta_C-rows.CI_low,rows.CI_high-rows.delta_C]),
                fmt='o',markersize=5,capsize=3,color='#244e76',ecolor='#779bb8',lw=1.5)
            ax.set_yticks(y,labels if j==0 else ['']*4); ax.invert_yaxis()
            ax.set_title(('Motif only' if kind=='T' else 'Clinical + motif')+' | '+('Patient CV' if j==0 else 'Source holdout'))
            ax.grid(axis='x',alpha=.18); ax.set_xlim(-.02,.02); ax.set_xticks([-.02,-.01,0.,.01,.02])
            if i==1: ax.set_xlabel('Paired change in 2-year Uno C')
    fig.suptitle('No stable improvement over the selected tissue anchors\nM0_REG_ON (0.630092) / M1_AREA_LOCAL_ON (0.666489)',fontsize=12)
    fig.supxlabel('Bars: 95% paired bootstrap conditional on fixed OOF predictions. Primary inner splits only.',fontsize=9)
    out=ROOT/'results/combined'
    fig.savefig(out/'paired_gain_comparison.pdf',bbox_inches='tight')
    fig.savefig(out/'paired_gain_comparison.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
    print('PLOT COMPLETE',flush=True)


if __name__=='__main__':
    main()
