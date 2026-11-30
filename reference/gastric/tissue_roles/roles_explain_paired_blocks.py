"""J4: explain the prescribed paired response using the exact four eta blocks."""
from common import *

BLOCKS=['target_block','other_AP_or_composition','coarse_global','coarse_local_and_flags']
MODEL='CT/CLOSURE_FULL111/slot25'

def mdtable(d):
    lines=['| '+' | '.join(d.columns)+' |','| '+' | '.join(['---']*len(d.columns))+' |']
    for row in d.itertuples(index=False,name=None):
        lines.append('| '+' | '.join('NA' if pd.isna(v) else f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)

def main():
    assert read(OUT/'J4_COMPLETE.json')['passed']
    d=frame(OUT/'label_state_responses.tsv')
    keys=['patient_id','source_id','selection_rank','question_id','k','seed','model_identity']
    values=['delta_eta_'+b for b in BLOCKS]+['delta_eta','delta_risk730_pp','mask_id']
    records=[]
    for arm in ['L','R']:
        a=d[d.arm.eq('M')][keys+values];b=d[d.arm.eq(arm)][keys+values]
        joined=a.merge(b,on=keys,suffixes=('_M','_control'),validate='one_to_one')
        out=joined[keys].copy();out['contrast']='M-'+arm
        out['M_mask_id']=joined.mask_id_M;out['control_mask_id']=joined.mask_id_control
        for block in BLOCKS:out[block]=joined['delta_eta_'+block+'_M']-joined['delta_eta_'+block+'_control']
        out['delta_eta_contrast']=joined.delta_eta_M-joined.delta_eta_control
        out['delta_risk_pp_contrast']=joined.delta_risk730_pp_M-joined.delta_risk730_pp_control
        out['eta_sum_error']=abs(out[BLOCKS].fillna(0).sum(axis=1)-out.delta_eta_contrast)
        assert out.eta_sum_error.max()<=1e-10
        records.append(out)
    seed=pd.concat(records,ignore_index=True);save('paired_block_seed_contrasts.tsv',seed)
    group=[k for k in keys if k!='seed']+['contrast'];metrics=BLOCKS+['delta_eta_contrast','delta_risk_pp_contrast']
    patient=seed.groupby(group,dropna=False).agg(**{n:(n,'mean') for n in metrics},paired_seeds=('seed','nunique'),max_eta_sum_error=('eta_sum_error','max')).reset_index()
    patient['complete_all5']=patient.paired_seeds.eq(5);save('paired_block_patient_summary.tsv',patient)
    complete=patient[patient.complete_all5];expected=frame(OUT/'patient_paired_summary.tsv');expected=expected[expected.complete_all5]
    idcols=['patient_id','question_id','k','model_identity','contrast']
    assert set(complete[idcols].itertuples(index=False,name=None))==set(expected[idcols].itertuples(index=False,name=None))
    reference=seed.merge(frame(OUT/'node_paired_contrasts.tsv').query('paired_success')[keys+['contrast','delta_eta_contrast']],on=keys+['contrast'],suffixes=('','_reference'),validate='one_to_one')
    assert len(reference)==len(seed) and abs(reference.delta_eta_contrast-reference.delta_eta_contrast_reference).max()<=1e-10
    summary=complete.groupby(['question_id','k','model_identity','contrast']).agg(patients=('patient_id','nunique'),sources=('source_id','nunique'),**{n:(n,'mean') for n in metrics}).reset_index()
    save('paired_block_contribution_summary.tsv',summary)
    primary=summary[summary.question_id.eq('Q_PCPC')&summary.k.eq(4)&summary.model_identity.eq(MODEL)&summary.contrast.eq('M-L')].iloc[0]
    prose=f'在预定主比较的 {int(primary.patients)} 位完整患者中，M−L 的整个 S02/S02/S19 注册组成块贡献为 {primary.target_block:+.6g}，其余 AP/组成为 {primary.other_AP_or_composition:+.6g}，coarse 全局为 {primary.coarse_global:+.6g}，coarse 局部/标记为 {primary.coarse_local_and_flags:+.6g}；四块共同形成 Δη_M−Δη_L={primary.delta_eta_contrast:+.6g}。这些是同患者、同 seed、同冻结模型的精确贡献差，再先在患者内平均五 seed、后患者等权汇总。它把实际表示变化连接到完整响应，不把角色、某一种计数或整个注册块解释为独立生物学效应。'
    main_table=summary[summary.model_identity.eq(MODEL)].drop(columns='model_identity')
    marker='### 配对响应差的四块结构贡献'
    supplement=marker+'\n\n'+prose+'\n\n'+mdtable(main_table)+'\n\nOLD9 的 target_block 为 NA：该模型无此独立精确表示，另三块仍精确加回其完整响应差。风险百分点通过冻结生存函数映射，不按四块相加。完整四模型、逐患者和逐 seed 记录见 paired_block_contribution_summary.tsv、paired_block_patient_summary.tsv、paired_block_seed_contrasts.tsv。\n'
    (OUT/'paired_structural_contribution_explanation.md').write_text(supplement)
    p=OUT/'structural_explanations.md';text=p.read_text()
    assert marker not in text and '\n\n## 5. ' in text
    p.write_text(text.replace('\n\n## 5. ','\n\n'+supplement+'\n\n## 5. ',1))
    p=OUT/'RESULTS.html';text=p.read_text();anchor='<h2>完整结构解释与验收文件</h2>';assert anchor in text
    links=' · '.join(f'<a href="{n}">{n}</a>' for n in ['paired_structural_contribution_explanation.md','paired_block_contribution_summary.tsv','paired_block_patient_summary.tsv','paired_block_seed_contrasts.tsv'])
    p.write_text(text.replace(anchor,'<h2>同患者配对差的四块结构贡献</h2><p>'+prose+'</p>'+main_table.to_html(index=False,float_format=lambda x:f'{x:.6g}')+'<p>'+links+'</p>'+anchor,1))
    p=OUT/'MOTIF_INTERPRETABILITY_FINDINGS_ADDENDUM.md';p.write_text(p.read_text()+'\n\n'+supplement)
    verification=dict(passed=True,at=now(),paired_seed_rows=len(seed),complete_patient_comparisons=len(complete),max_eta_sum_error=float(seed.eta_sum_error.max()),same_pair_and_five_seed_population_as_primary_results=True,no_response_selection=True,no_model_or_rule_fits=True)
    js(OUT/'PAIRED_BLOCK_VALIDATION.json',verification)
    receipt=read(OUT/'J4_COMPLETE.json');receipt.update(paired_structural_response_contributions_complete=True,paired_block_validation=verification);js(OUT/'J4_COMPLETE.json',receipt)
    say('PAIRED_STRUCTURAL_CONTRIBUTIONS_COMPLETE',**verification)

if __name__=='__main__':main()
