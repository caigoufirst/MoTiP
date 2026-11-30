"""Independent finite audit, paired representation contrasts, final artifacts."""
from pathlib import Path
import json,shutil,pickle
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from . import common as c

def deliver():
    from point_baseline_prediction import Data,prepare,surv_values,event_weights
    from sksurv.metrics import concordance_index_ipcw
    d=c.DATA/'prediction';old=c.REGION_STATS;data=Data();reg=data.reg
    assert c.digest(d/'inputs/patients.parquet')==c.digest(old/'inputs/patients.parquet')
    assert c.digest(d/'inputs/splits.json')==c.digest(old/'inputs/splits.json')
    assert reg['bootstrap']==c.read_json(old/'protocol/registration.json')['bootstrap']
    pred=pd.read_parquet(d/'results/outer_validation_predictions.parquet');oldpred=pd.read_parquet(old/'results/outer_validation_predictions.parquet')
    report=pd.read_csv(d/'results/c_index_and_paired_deltas.tsv',sep='\t');oldreport=pd.read_csv(old/'results/c_index_and_paired_deltas.tsv',sep='\t')
    clinical_controls={}
    for model in ['P0','T0']:
        left=pred[pred.model==model].sort_values(['repeat','row_index']);right=oldpred[oldpred.model==model].sort_values(['repeat','row_index'])
        assert left[['patient_id','repeat','row_index','fold']].equals(right[['patient_id','repeat','row_index','fold']])
        error=float(np.max(np.abs(left.risk_tau.to_numpy()-right.risk_tau.to_numpy())));assert error<1e-10
        clinical_controls[model]={'rows':len(left),'maximum_absolute_prediction_difference':error}
    assert len(pred)==345*5*5 and not pred.duplicated(['patient_id','repeat','model']).any()
    folds=[]
    for j,s in enumerate(data.splits):
        path=d/'folds'/f"r{s['repeat']}_f{s['fold']}";receipt=c.read_json(path/'complete.json')
        assert receipt['status']=='complete' and receipt['registration_sha256']==c.digest(d/'protocol/registration.json')
        tr=np.asarray(s['train']);te=np.asarray(s['test'])
        for model in ['M0','P0','M1','T0','T1']:
            p=pred[(pred['repeat']==s['repeat'])&(pred.fold==s['fold'])&(pred.model==model)].sort_values('row_index')
            assert np.array_equal(p.row_index,te)
            w=event_weights(data.y[tr],data.y[te],data.tau);assert np.allclose(w,p.Uno_event_weight,rtol=0,atol=1e-12)
            score=concordance_index_ipcw(data.y[tr],data.y[te],p.risk_tau.to_numpy(),tau=data.tau)[0]
            saved=next(m['C'] for m in receipt['models'] if m['model']==model);assert abs(score-saved)<1e-12
            if j in (0,20):
                prep=prepare(data,tr,te,model)
                with (path/f'{model}_model.pkl').open('rb') as f:artifact=pickle.load(f)
                reproduced=1-surv_values(artifact['model'],prep['test'],[data.tau],artifact['alpha'])[:,0]
                assert np.allclose(reproduced,p.risk_tau.to_numpy(),rtol=0,atol=1e-12)
        folds.append({'slot':j,'repeat':s['repeat'],'fold':s['fold'],'status':'complete','models':5,'elapsed_seconds':receipt['elapsed_seconds']})
    # Direct comparable-pair loop, independent of the aggregation matrix builder.
    independent=[]
    for (repeat,model),g in pred.groupby(['repeat','model']):
        g=g.sort_values('row_index');tt=g.time.to_numpy();ev=g.event.to_numpy(bool);rr=g.risk_tau.to_numpy();ww=g.Uno_event_weight.to_numpy()
        numerator=denominator=0.
        for i in range(len(g)):
            if not ww[i]:continue
            allowed=(tt>tt[i])|((tt==tt[i])&~ev)
            difference=rr[i]-rr[allowed]
            numerator+=ww[i]*np.sum((difference>1e-8)+.5*(np.abs(difference)<=1e-8));denominator+=ww[i]*int(allowed.sum())
        independent.append({'repeat':repeat,'model':model,'C':numerator/denominator})
    independent=pd.DataFrame(independent)
    for model,group in independent.groupby('model'):
        saved=report[(report.metric=='C')&(report.comparison==model)].estimate.iloc[0];assert abs(group.C.mean()-saved)<1e-12
    feature=pd.read_parquet(d/'results/feature_selection_stability.parquet');motif=pd.read_parquet(d/'results/motif_selection_stability.parquet')
    dictionary=pd.read_parquet(d/'inputs/motif_dictionary.parquet')
    stability_summary={}
    for model in ['M0','M1','T1']:
        coef=np.load(d/f'results/{model}_coefficients_all25.npy');chosen=np.abs(coef)>1e-8
        table=feature[feature.model==model].sort_values('feature_id');mt=motif[motif.model==model]
        assert coef.shape==(3*data.k,25) and np.array_equal(chosen.sum(1),table.n_selected)
        assert np.array_equal((coef>1e-8).sum(1),table.positive) and np.array_equal((coef< -1e-8).sum(1),table.negative)
        for col,q in [('q25',.25),('median',.5),('q75',.75)]:
            assert np.allclose(np.quantile(coef,q,axis=1),table['all25_'+col],equal_nan=True)
            expected=np.asarray([np.quantile(row[sel],q) if np.any(sel) else np.nan for row,sel in zip(coef,chosen)])
            assert np.allclose(expected,table['selected_'+col],equal_nan=True)
        bytype=chosen.reshape(3,data.k,25).any(0).sum(1)
        assert np.array_equal(mt.set_index('type_key').loc[dictionary.type_key].n_selected_any_feature.to_numpy(),bytype)
        table.sort_values(['n_selected','feature_id'],ascending=[False,True]).head(100).to_csv(d/f'results/{model}_top100_feature_stability.tsv',sep='\t',index=False)
        ranked=mt.merge(dictionary,on='type_key').sort_values(['n_selected_any_feature','type_key'],ascending=[False,True])
        ranked.head(100).to_csv(d/f'results/{model}_top100_motif_stability.tsv',sep='\t',index=False)
        stability_summary[model]={'ever_selected_motif_types':int(np.sum(bytype>0)),'maximum_selected_out_of25':int(bytype.max()),
            'types_selected_at_least13':int(np.sum(bytype>=13)),'types_selected_at_least20':int(np.sum(bytype>=20))}
    boot=np.load(d/'results/paired_bootstrap_2000.npz');oldboot=np.load(old/'results/paired_bootstrap_2000.npz')
    contrasts=[]
    for model in ['M0','M1','T1']:
        q=report[(report.metric=='C')&(report.comparison==model)].iloc[0];r=oldreport[(oldreport.metric=='C')&(oldreport.comparison==model)].iloc[0]
        lo,hi=np.quantile(boot[model]-oldboot[model],[.025,.975])
        contrasts.append({'comparison':f'point_{model}-region_{model}','estimate':float(q.estimate-r.estimate),'CI95_low':float(lo),'CI95_high':float(hi),
            'point_C':float(q.estimate),'region_C':float(r.estimate),'patients':345,'tau_days':730,
            'paired_bootstrap_replicates':2000,'interval_scope':'same patient multiplicities; conditional on fixed OOF and full-P356 states'})
    pd.DataFrame(contrasts).to_csv(c.RESULT/'point_vs_region_paired_deltas.tsv',sep='\t',index=False)
    pd.DataFrame(folds).to_csv(d/'results/completed_outer_trainings.tsv',sep='\t',index=False)
    pd.DataFrame(columns=['slot','repeat','fold','reason']).to_csv(d/'results/failed_or_missing_outer_trainings.tsv',sep='\t',index=False)
    for name,sha in c.read_json(c.DATA/'provenance/source_binding.json')['sha256'].items():assert c.digest(c.ROOT/name)==sha
    for name,sha in c.read_json(c.MANIFEST/'input_lock.json')['source_complete_receipts'].items():assert c.digest(name)==sha
    admission=c.read_json(c.DATA/'provenance/resource_admission.json')
    assert all(c.digest(c.ROOT/n)==h for n,h in admission['cell_source_sha256'].items())
    audit={'status':'passed','UTC':c.now(),'source_complete_receipts_unchanged':356,'outer_trainings':25,'models':125,
        'fold_Uno_and_censor_weights_checked':125,'direct_repeat_Uno_reductions':25,'saved_model_replay':10,
        'feature_coefficients_checked':int(3*3*data.k*25),'paired_clinical_controls':clinical_controls,
        'same_patients_and_splits':True,'cell_bound_sources_unchanged':len(admission['cell_source_sha256']),
        'source_binding_unchanged':True,'failed_or_missing_outer_trainings':0}
    repair=c.DATA/'provenance/numerical_convergence_repair_20260922'
    amendment=c.read_json(repair/'numerical_amendment.json')
    assert c.read_json(repair/'stable_solver_validation.json')['status']=='passed'
    for path,sha in c.read_json(repair/'pre_amendment/completed_receipt_hashes.json').items():assert c.digest(path)==sha
    solver=c.read_json(d/'folds/r4_f0/M0_solver.json')
    assert solver['kkt_residual_max']<=1e-7 and abs(solver['alpha']-amendment['selected_alpha'])<1e-14
    audit['numerical_repair']={'registered_fit':'r4_f0/M0','prior_356_assets_and_24_fold_receipts_unchanged':True,
        'same_selected_alpha':True,'heldout_scores_used_to_choose_repair':False,'solver':solver}
    c.write_json(c.RESULT/'delivery_verification.json',audit)
    assets=c.read_json(c.RESULT/'asset_summary.json')
    final={'status':'complete','UTC':c.now(),'assets':assets,'prediction':c.read_json(d/'results/summary.json'),
        'point_vs_region_paired_deltas':contrasts,'selection_stability':stability_summary,'verification':audit,
        'strict_end_to_end_validation':False,'cell_production_modified':False}
    c.write_json(c.RESULT/'summary.json',final)
    c.write_json(c.RESULT/'progress.json',{'status':'complete','UTC':c.now(),'complete_WSIs':356,'required_WSIs':356,'complete_outer_trainings':25,'successful_models':125,'failures':[]})
    lines=['# 质点baseline与区域C/P对比','',
        f'完成356/356张，{assets["nodes"]}个区域代表点、{assets["edges"]}条点边、{assets["instances"]}个实例、{assets["motif_types"]}种具体motif。当前失败0。',
        '', '每个冻结parent选择最接近面积质心的域内0.5µm像素中心；点距≤224µm建边，无C/P边型、无滑窗或半径搜索。三张历史Q全部点/边/类型/实例回归通过。',
        '来源面积为参与parent全D并集，密度为实例/mm²；原C/P使用局部窗口支持和locus/mm²。比较的是完整表示，不能将差异只归因于连边规则。来源支持未被定义为细胞carrier。',
        '', '345人/134事件，与区域分析使用完全相同的患者顺序、25次外层/75内层拆分、730天tau、临床、超参网格和训练预处理。25×5模型全部完成。',
        '全P356共享组织表示条件下的开发探索；不是严格端到端验证。95%区间为2000次患者配对bootstrap，条件于固定OOF，不包含重训练不确定性。',
        '', '| 模型 | 点图Uno C | 区域C/P Uno C |','|---|---:|---:|']
    for m in ['M0','P0','M1','T0','T1']:
        q=report[(report.metric=='C')&(report.comparison==m)].estimate.iloc[0];r=oldreport[(oldreport.metric=='C')&(oldreport.comparison==m)].estimate.iloc[0]
        lines.append(f'| {m} | {q:.4f} | {r:.4f} |')
    lines+=['','M0=motif-only；P0=临床；M1=临床+motif；T0=临床+S组成/面积；T1=T0+motif。',
        '', '| 配对比较 | ΔC | 95%区间 |','|---|---:|---|']
    for row in contrasts:lines.append(f'| {row["comparison"]} | {row["estimate"]:+.4f} | {row["CI95_low"]:+.4f} 至 {row["CI95_high"]:+.4f} |')
    q=report[report.comparison=='M1-P0'].iloc[0]
    lines+=['',f'点图临床增量M1−P0：{q.estimate:+.4f}，95%区间[{q.CI95_low:+.4f}, {q.CI95_high:+.4f}]。',
        '', '全部C/ΔC及次要评价见prediction/results；25次频率、正负方向计数、入选条件及含零系数分布已完整保存。方向一致性100%只以入选训练为分母。',
        '', '| 模型 | 最高motif入选次数 | ≥20/25类型数 |','|---|---:|---:|']
    for m,v in stability_summary.items():lines.append(f'| {m} | {v["maximum_selected_out_of25"]}/25 | {v["types_selected_at_least20"]} |')
    lines+=['', '资产：slides/<WSI>/nodes.parquet、edges.parquet、CSR；catalogue/instances_*.parquet、type/parent/instance索引。原真实D/atoms通过冻结manifest追溯。results/cohort为356人三矩阵。',
        '完成/失败：results/completed.tsv、failed_or_missing.tsv；prediction/results/completed_outer_trainings.tsv、failed_or_missing_outer_trainings.tsv。',
        '独立核验：results/necessary_validation.json、pilot_validation.json、各片verification.json、delivery_verification.json。细胞绑定源未改、未发送信号；原区域资产与原统计结果保留。',
        '', '恢复入口：bash scripts/run_point_baseline.sh < scripts/v16_point_baseline_entry.py。先确认无活态；成功收据同版复用，失败证据保留。当前已完成，无需重启。',
        '严格折内表示验证及组织背景中的细胞motif第二阶段尚未执行；既有两阶段方案保持。']
    lines+=['', '数值修复：r4_f0的M0原Coxnet路径在10万、50万及100万次迭代均未收敛，冷启动所选alpha出现权重过大错误。保留全部失败记录，离线归档后仅对此拟合采用log-domain Breslow elastic-net求解；alpha=0.007637606657373422、l1_ratio=0.9及内层选择保持。独立KKT残差≤1e−7、逐风险集梯度、数值差分、合成Coxnet与三个成功训练对照通过。',
        '其余24折成功收据保持；修复不使用验证集表现，未改图、特征、拆分、超参网格或评价口径。原Coxnet容差是更新准则，新求解器以独立KKT准则验收，不能将两者称为相同停止准则。完整修订与旧版本位于provenance/numerical_convergence_repair_20260922。']
    (c.RESULT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (c.DATA/'README.md').write_text('# 质点baseline已完成\n\n主要结果：[完整报告](results/REPORT.md)。数值：[质点/区域配对ΔC](results/point_vs_region_paired_deltas.tsv)。统计：[C与临床增量](prediction/results/c_index_and_paired_deltas.tsv)。\n\n全部数据保存在本目录，原D/parent/atom只读引用。\n')
    # Standalone shareable comparison plot.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    for j,(label,frame,color) in enumerate([('point',report,'tab:blue'),('region C/P',oldreport,'tab:orange')]):
        rows=frame[(frame.metric=='C')&frame.comparison.isin(['M0','P0','M1'])].set_index('comparison').loc[['M0','P0','M1']]
        ax.errorbar(rows.estimate,np.arange(3)+(j-.5)*.15,xerr=np.vstack([rows.estimate-rows.CI95_low,rows.CI95_high-rows.estimate]),fmt='o',capsize=3,label=label,color=color)
    ax.set_yticks(range(3),['motif-only','clinical','clinical + motif']);ax.set_xlabel('Uno C at 730 days; conditional developmental OOF');ax.legend();fig.tight_layout()
    fig.savefig(c.RESULT/'point_vs_region_C.pdf');fig.savefig(c.RESULT/'point_vs_region_C.png',dpi=180);plt.close(fig)
    print(json.dumps({'status':'complete','assets':assets,'paired_deltas':contrasts},ensure_ascii=False),flush=True)
