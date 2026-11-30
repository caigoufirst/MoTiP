"""Exactly four registered figure groups; unsupported panels display NA."""
from common4 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def panel_na(ax,title,reason):
    ax.set_title(title);ax.text(.5,.5,'NA\n'+reason,ha='center',va='center',transform=ax.transAxes,fontsize=12,color='#53677b');ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_color('#d5dce3')
def finish(fig,name):
    fig.tight_layout()
    for extension in ['png','svg','pdf']:fig.savefig(RUN/'figures'/(name+'.'+extension),dpi=180,bbox_inches='tight')
    plt.close(fig)
def main():
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    b=frame(RUN/'PATIENT_B_CT.tsv');st=frame(RUN/'CT_STRUCTURE_RESPONSES.tsv');m=frame(RUN/'OS_METRICS.tsv');cal=frame(RUN/'OS_CALIBRATION.tsv');flow=frame(RUN/'OS_COHORT_FLOW.tsv')
    for name,d in [('CT_AREA_EFFICIENCY',b),('CT_STRUCTURE_MECHANISM',st),('OS_DISCRIMINATION',m),('OS_CALIBRATION_SUPPORT',cal)]:table(RUN/'figures'/(name+'_SOURCE.tsv'),d)
    f,axes=plt.subplots(1,2,figsize=(10,3.8));good=b[b.status.eq('complete')]
    if len(good):
        a=good.D_B_CT.to_numpy();axes[0].scatter(np.sort(a),np.arange(len(a)),s=12,color='#117c8a');axes[0].axvline(0,c='#666',lw=1);axes[0].set(xlabel='Paired efficiency difference',ylabel='Patients sorted for display',title='CT: M19 versus W')
        axes[1].hist(good[['E_M_seed_mean','E_W']].to_numpy(),label=['M19 seed mean','W'],bins=15);axes[1].legend();axes[1].set(title='Actual fixed-budget efficiency',xlabel='E',ylabel='Patients')
    else:
        panel_na(axes[0],'CT area efficiency: primary comparison','Verified clinical mapping unavailable')
        axes[1].barh(['Selected patients','Original AB-applicable','CT semantics admitted'],[300,239,0],color=['#7293a5','#147d8c','#d4dce2']);axes[1].set(xlabel='Patients',title='Original eligibility retained');axes[1].set_xlim(0,330)
        for i,x in enumerate([300,239,0]):axes[1].text(x+3,i,str(x),va='center')
    finish(f,'CT_AREA_EFFICIENCY')
    f,axes=plt.subplots(1,2,figsize=(10,3.8));four=st[st.task.eq('four_state')]
    if len(four) and 'I_eta' in four and four.I_eta.notna().any():
        a=four.dropna(subset=['I_eta']);axes[0].scatter(np.arange(len(a)),a.I_eta,s=12);axes[0].axhline(0,c='#555',lw=1);axes[0].set(title='CT same-instance context interaction',ylabel='I_eta',xlabel='Patients')
    else:panel_na(axes[0],'CT structural and four-state responses','Clinical input semantics unresolved\nOriginal pools: four-state 243; C02 75; pair 65')
    m2=frame(RUN/'CT_M1_M2.tsv')
    if 'K' in m2 and m2.K.notna().any():
        for task,d in m2.dropna(subset=['K']).groupby('task'):
            x=np.sort(d.K);axes[1].plot(x,np.arange(1,len(x)+1)/len(x),label=task)
        axes[1].legend(fontsize=7);axes[1].set(title='CT M2: per-seed K, then patient mean',xlabel='Cancellation K',ylabel='Empirical cumulative fraction')
    else:panel_na(axes[1],'CT M1/M2','Historical CT adapter independently checked\nExternal CT readouts pending clinical mapping')
    finish(f,'CT_STRUCTURE_MECHANISM')
    f,axes=plt.subplots(1,2,figsize=(10,3.8))
    for ax,metric,title in zip(axes,['Uno_C730','Brier730'],['730-day IPCW concordance','730-day IPCW Brier']):
        d=m[m.metric.eq(metric)&m.value.notna()]
        if len(d):
            labels=d.model_identity.tolist();v=d.value.to_numpy();ax.errorbar(v,np.arange(len(v)),xerr=np.vstack([v-d.lower.to_numpy(),d.upper.to_numpy()-v]),fmt='o');ax.set_yticks(np.arange(len(v)),labels,fontsize=8);ax.set_title(title);ax.set_xlabel('Estimate and 95% patient CI')
        else:panel_na(ax,title,'OS endpoint/time definition unresolved\nNo patient outcome performance computed')
    finish(f,'OS_DISCRIMINATION')
    f,axes=plt.subplots(1,2,figsize=(10,3.8));valid=cal[cal.KM_risk730.notna()]
    if len(valid):
        for model,d in valid.groupby('model_identity'):axes[0].plot(d.mean_predicted_risk,d.KM_risk730,'o-',label=model)
        axes[0].plot([0,1],[0,1],':',c='#aaa');axes[0].legend(fontsize=7);axes[0].set(xlabel='Mean original predicted risk',ylabel='Group KM risk at 730 days',title='Fixed prediction-quantile calibration')
        unique=flow[flow.included].drop_duplicates('patient_id');axes[1].hist(unique.time_days,bins=20,color='#147d8c');axes[1].axvline(730,c='#9b632d');axes[1].set(xlabel='Verified follow-up days',ylabel='Patients',title='Follow-up support')
    else:
        panel_na(axes[0],'730-day calibration','Valid time/event pairs unavailable\nNo fitted or fabricated calibration curve')
        panel_na(axes[1],'Follow-up and censoring support','Units, origin and censoring rule unverified\nRaw time magnitudes are not interpreted as days')
    finish(f,'OS_CALIBRATION_SUPPORT')
if __name__=='__main__':main()
