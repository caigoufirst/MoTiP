"""Standalone actual-data figures and their exact tabular sources."""
from runlib import *
os.environ['MPLCONFIGDIR']=str(RUN/'cache/final_matplotlib')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def frame(name):return pd.read_csv(RUN/'external_runtime/results'/name,sep='\t',float_precision='round_trip')
def store(fig,name):
    fig.tight_layout()
    for ext in ['svg','png','pdf']:fig.savefig(RUN/'figures'/(name+'.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)

def main():
    folder=RUN/'figures';folder.mkdir(exist_ok=True);ext=RUN/'external_runtime'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    pools=read(RUN/'locks/QUERY_LOCK.json')['pools']
    flow=[('Received SVS',505),('Mapped slides',493),('Mapped unique IDs',492),('Selected patients',300),('Pixel QC accepted',len(list((RUN/'datasets/engineering_pixel_QC').glob('*/COMPLETE.json')))),('Encoded',len(list((ext/'datasets/inputs').glob('*/ENCODING_COMPLETE.json')))),('Original graphs accepted',read(RUN/'results/X1_COMPLETE.json')['accepted_originals'])]+list(pools.items())
    pd.DataFrame(flow,columns=['stage','count']).to_csv(folder/'COHORT_FLOW_SOURCE.tsv',sep='\t',index=False)
    fig,ax=plt.subplots(figsize=(10,5));names,values=zip(*flow);ax.barh(np.arange(len(flow)),values,color=['#a7b6c4']*3+['#167d8d']*4+['#679c87']*len(pools));ax.set_yticks(np.arange(len(flow)),names);ax.invert_yaxis();ax.set_xlabel('Actual slides or operational patient IDs, as labelled')
    for y,v in enumerate(values):ax.text(v+3,y,str(v),va='center')
    ax.set_xlim(0,560);store(fig,'COHORT_FLOW')
    a=frame('PATIENT_A_ENDPOINTS.tsv');b=frame('PATIENT_B_T_SENSITIVITY.tsv');ci=frame('ENDPOINT_ESTIMATES.tsv');source=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,d,col,name,title in [(axes[0],a,'D_A','D_A','A: fixed-rule identification'),(axes[1],b,'D_B_T','D_B_T_sensitivity','B: T sensitivity, CT primary pending')]:
        values=d[col].dropna().to_numpy(float) if col in d else np.array([]);vals=np.sort(values)
        if len(vals):
            ax.scatter(vals,np.arange(len(vals)),s=14,color='#167d8d',alpha=.65);row=ci[ci.endpoint.eq(name)].iloc[0];ax.axvline(row['estimate'],color='#aa6532',label='Patient mean');ax.axvspan(row.lower,row.upper,color='#aa6532',alpha=.13,label='97.5% paired CI')
            source+=d.assign(figure_endpoint=name).to_dict('records');ax.legend(fontsize=8)
        else:ax.text(.5,.5,'No complete applicable pairs',transform=ax.transAxes,ha='center')
        ax.axvline(0,color='#444',lw=.7);ax.set_title(title);ax.set_xlabel('Paired difference');ax.set_ylabel('Patients sorted only for display')
    pd.DataFrame(source).to_csv(folder/'PAIRED_RESULTS_SOURCE.tsv',sep='\t',index=False);store(fig,'PAIRED_RESULTS')
    four=frame('FOUR_STATE_RESPONSES.tsv');m2=frame('M2_PATIENT_METRICS.tsv');source=[];fig,axes=plt.subplots(1,2,figsize=(11,4))
    if len(four):
        for x,col in enumerate(['E_CC','E_CP','I_eta']):
            v=four[col].to_numpy(float);axes[0].scatter(np.full(len(v),x)+np.linspace(-.12,.12,len(v)),v,s=13,alpha=.6,color=['#167d8d','#aa6532','#728853'][x]);source+=four.assign(figure_readout=col,value=v).to_dict('records')
        axes[0].set_xticks(range(3),['X in CC','X in CP','Interaction I_eta']);axes[0].axhline(0,color='#444',lw=.7)
    else:axes[0].text(.5,.5,'No accepted four-state holders',transform=axes[0].transAxes,ha='center')
    axes[0].set_title('Same-instance four-state effects, T');axes[0].set_ylabel('Frozen-model eta difference')
    if len(m2) and 'K' in m2:
        for name,d in m2.groupby('task'):
            # One displayed registered dose per tissue path; selection fixed at qmax.
            if name in ['M19','W']:d=d[d.q.eq(.025)]
            v=np.sort(d.K.dropna().to_numpy(float))
            if len(v):axes[1].plot(v,np.arange(1,len(v)+1)/len(v),label=name)
        if axes[1].lines:axes[1].legend(fontsize=7)
        else:axes[1].text(.5,.5,'K undefined: zero block activity',transform=axes[1].transAxes,ha='center')
        axes[1].set_xlim(0,1)
    else:axes[1].text(.5,.5,'No nonzero block activity',transform=axes[1].transAxes,ha='center')
    axes[1].set_title('M2: per-seed K then patient mean');axes[1].set_xlabel('Cancellation K');axes[1].set_ylabel('Empirical cumulative fraction')
    pd.DataFrame(source).to_csv(folder/'STRUCTURE_MECHANISM_SOURCE.tsv',sep='\t',index=False);m2.to_csv(folder/'M2_FIGURE_SOURCE.tsv',sep='\t',index=False);store(fig,'STRUCTURE_MECHANISM')

if __name__=='__main__':main()
