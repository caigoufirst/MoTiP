"""Standalone local report, figure source tables and reproducibility manifest."""
from .runtime import *
single_threads()
import base64
import html
import tarfile
import numpy as np
import pandas as pd


def table(frame):return frame.to_html(index=False,border=0,na_rep='NA',float_format=lambda x:f'{x:.6g}',escape=True)


def atomic_text(path,text):
    p=writable(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
    with tmp.open('w') as f:f.write(text);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def deliver():
    lock=read(WORK/'locks/ANALYSIS_LOCK.json');acceptance=read(WORK/'audit/FINAL_INDEPENDENT_ACCEPTANCE.json')
    root=WORK/'results/statistics';receipt=read(root/'COMPLETE.json')
    if not reusable(root/'COMPLETE.json',receipt['input']):raise ValueError('Unverified final statistics')
    registry=read(WORK/'models/MODEL_REGISTRY.json');out=Path(CONFIG['output_root']);out.mkdir(parents=True,exist_ok=True)
    identity=dict(analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),independent_acceptance=artifact(WORK/'audit/FINAL_INDEPENDENT_ACCEPTANCE.json'),
                  statistics=artifact(root/'COMPLETE.json'),code=artifact(__file__))
    rp=out/'DELIVERY_COMPLETE.json'
    if reusable(rp,identity):return read(rp)
    if rp.exists():raise ValueError('Completed delivery changed; preserve it before repair')
    for name in ('RESULTS.html','FINAL_ACCEPTANCE.json','README_REPRODUCE.txt'):
        p=out/name
        if p.exists():
            dest=out/'history'/('before_final_'+sha(p))/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():shutil.copyfile(p,dest)
    source=out/'source_tables';source.mkdir(exist_ok=True)
    for p in (root/'source_tables').glob('*'):
        if p.is_file():shutil.copyfile(p,source/p.name)
        if p.suffix=='.parquet':pd.read_parquet(p).to_csv(source/(p.stem+'.csv'),index=False)
    for name in ('PREDICTOR_DIAGNOSTICS.json','STATISTICAL_SCOPE.json','patient_bootstrap_indices.npy','bootstrap_effect_draws.npz'):
        shutil.copyfile(root/name,out/name)
    rows=[]
    for f in range(5):
        v=read(WORK/'audit/fold_coverage'/f'fold_{f}.json');target=v['main_target']
        rows.append(dict(fold=f,training_n=v['training_n'],test_n=v['all_included_test_patients'],training_legal_candidates=v['legal_candidates'],
            main_composition=target['composition'] if target else None,source_state=target['source_state'] if target else None,fixed_recipient=target['fixed_recipient_state'] if target else None,
            test_operable=v['test_operable'],all_four_arms_act=v['test_actual_action_all_four_arms'],same_instance_PCC=v['same_instance_PCC']))
    coverage=pd.DataFrame(rows);coverage.to_csv(source/'fold_coverage.csv',index=False)
    ct=pd.read_parquet(source/'CT_intervals.parquet');t=pd.read_parquet(source/'T_intervals.parquet');hits=pd.read_parquet(source/'CT_hit_rate_intervals.parquet');area=pd.read_parquet(source/'CT_conditional_area_intervals.parquet')
    primary=ct[ct.role.eq('co_primary')];direction=pd.read_parquet(source/'CT_fold_directions.parquet');mechanisms=pd.read_parquet(source/'mechanism_intervals.parquet')
    os.environ.setdefault('MPLCONFIGDIR',str(WORK/'cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=out/'figures';figures.mkdir(exist_ok=True);images=[]
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(5);ax.bar(x-.18,coverage.test_n,.36,label='Included');ax.bar(x+.18,coverage.test_operable,.36,label='Original target operable');ax.set(xlabel='Outer fold',ylabel='Patients',xticks=x,title='Coverage under training-selected targets');ax.legend();fig.tight_layout()
    for ext in ('png','svg','pdf'):fig.savefig(figures/('fold_coverage.'+ext),dpi=150)
    plt.close(fig);images.append(('fold_coverage.png','Patient coverage in each outer fold'))
    fig,ax=plt.subplots(figsize=(8,3.5));y=np.arange(len(primary));e=primary.estimate.to_numpy(float);lo=primary.lower.to_numpy(float);hi=primary.upper.to_numpy(float);valid=np.isfinite(e)&np.isfinite(lo)&np.isfinite(hi)
    if valid.any():ax.hlines(y[valid],lo[valid],hi[valid]);ax.plot(e[valid],y[valid],'o')
    ax.axvline(0,color='gray',linewidth=1);ax.set(yticks=y,yticklabels=primary.contrast,xlabel='Mean patient paired E difference (97.5% CI)',title='CT two prespecified position comparisons');fig.tight_layout()
    for ext in ('png','svg','pdf'):fig.savefig(figures/('CT_primary_positions.'+ext),dpi=150)
    plt.close(fig);images.append(('CT_primary_positions.png','Co-primary location contrasts; positive results are not required'))
    primary.to_csv(source/'figure_CT_primary_positions.csv',index=False)
    model_index=[]
    for entry in registry['folds']:
        for a in (entry['models_pickle'],entry['completion']):
            if sha(a['path'])!=a['sha256']:raise ValueError('Delivery model checksum failure')
        model_index.append(entry)
    atomic_json(out/'MODEL_AND_ASSET_INDEX.json',dict(at=now(),models=model_index,analysis_lock=artifact(WORK/'locks/ANALYSIS_LOCK.json'),
        patient_results_root=str(WORK/'results/patients'),forward_root=str(WORK/'results/forwards'),compact_state_archive_root=str(WORK/'results/state_archives'),shared_inputs_root=str(WORK/'datasets'),
        per_patient_receipts=[artifact(p) for p in sorted((WORK/'results/patients').glob('fold_*/*/PATIENT_COMPLETE.json'))],models_are_retained_in_original_run=True))
    bundle=out/'CODE_ENV_LOCKS.tar.gz';tmp=bundle.with_name(bundle.name+'.pending')
    with tarfile.open(tmp,'w:gz') as tar:
        for name in ('code','locks','env/local_training/uv.lock','env/local_training/pyproject.toml','env/numeric.lock.txt','env/numeric.local.lock.txt','env/local_training.lock.txt','env/local_training.local.lock.txt','env/preparation.lock.txt','env/locked_wheelhouse/DOWNLOAD_RECEIPT.json','env/locked_wheelhouse/NUMERIC_DOWNLOAD_RECEIPT.json','env/locked_wheelhouse/TRAINING_EXTRA_DOWNLOAD_RECEIPT.json'):
            p=WORK/name
            if p.exists():tar.add(p,arcname=name,filter=lambda i:None if '__pycache__' in i.name or i.name.endswith(('.pyc','.lock')) and i.name!='env/local_training/uv.lock' else i)
        for name in ('NUMERIC_ENVIRONMENT.json','TRAINING_ENVIRONMENT.json','FINAL_INDEPENDENT_ACCEPTANCE.json','CLINICAL_DEFINITION_EVIDENCE.json','STORAGE_CAPACITY_V2.json'):
            tar.add(WORK/'audit'/name,arcname='audit/'+name)
    os.replace(tmp,bundle)
    limitations=acceptance['clinical_limitations'];limited=html.escape(json.dumps(limitations,ensure_ascii=False,indent=2))
    diagnostic=read(root/'PREDICTOR_DIAGNOSTICS.json');diagnostic_rows=[]
    for d in diagnostic:
        for name,v in d.get('metrics',{}).items():diagnostic_rows.append(dict(kind=d['kind'],fold=d['fold'],metric=name,**v))
    diagnosis=pd.DataFrame(diagnostic_rows);diagnosis.to_csv(source/'predictor_diagnostics.csv',index=False)
    image_html=''.join('<figure><img alt="'+html.escape(label)+'" src="data:image/png;base64,'+base64.b64encode((figures/name).read_bytes()).decode()+'"><figcaption>'+html.escape(label)+'</figcaption></figure>' for name,label in images)
    passed=bool(acceptance['passed'] and receipt['all_patient_tasks_complete'])
    body=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>COAD V1 Results</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:35px auto;padding:0 20px;color:#172230}}table{{border-collapse:collapse;display:block;overflow:auto;font-size:13px}}td,th{{padding:7px 12px;border-bottom:1px solid #ddd;text-align:left}}h1,h2{{color:#163e62}}img{{max-width:100%}}pre{{white-space:pre-wrap}}.status{{padding:14px;background:#eef3f7}}</style>
<h1>COAD 独立实验结果</h1><p class="status">{'既定实验与独立验收已完成' if passed else '验收未通过，不能作为完整成功交付'} · {html.escape(now())}</p>
<p>纳入 {len(lock['cohort']['included_patient_ids'])} 位患者，5 折患者级外层评价；所有字典、候选和模型在相应训练范围学习。CT 为主分析，T 为预定敏感性分析。是否观察到优势不作为完成标准。</p>
<p>motif 每原始父区域最多编辑一个 patch；global 使用完整阈值平台。同一位置规则的两种替换共享掩膜和实际面积。组织状态编号仅在本折字典内解释。</p>
<h2>逐折覆盖与训练侧目标</h2>{table(coverage)}{image_html}
<h2>两项主要位置比较</h2><p>主阈值为绝对风险变化 0.1 个百分点；配对患者、外层折内重采样 10,000 次，两个 CT 主比较使用 97.5% 区间。</p>{table(primary)}
<h2>各折方向</h2>{table(direction[direction.endpoint.eq('risk730_abs_0.001')])}
<h2>达标率与条件面积</h2>{table(hits[hits.endpoint.eq('risk730_abs_0.001')])}{table(area[area.endpoint.eq('risk730_abs_0.001')])}
<h2>CT 完整登记比较与敏感性</h2>{table(ct)}<h2>T 敏感性</h2>{table(t)}
<h2>结构辨识、同实例背景效应及数量/结构输入对照</h2><p>控制种子和规则先在患者内聚合。非线性两种映射等权汇总；线性结果单列。条件输入对照为描述性结果，不声明所有输入向量都对应可实现组织图。</p>{table(mechanisms)}
<h2>预测器区分度、校准与有效人数</h2>{table(diagnosis)}<p>完整校准权重、斜率、截距和不可估计原因见 PREDICTOR_DIAGNOSTICS.json；未据此重新校准模型。</p>
<h2>核验与临床定义范围</h2><p>独立复核患者与训练范围、物理支持、原始 baseline、完整前向读数、条件输入账本和患者级统计。无目标、无动作、未达阈值及技术失败分别记录。风险概率由完整模型重算，不按 η 的方式相加。</p>
<p>终点为所提供 GDC 字段衍生的、从初始病理诊断起算的全因生存。未声称获得独立临床再裁定：</p><pre>{limited}</pre>
<h2>可复现资产</h2><p>逐患者与图表源数据位于 source_tables；模型与逐状态资产索引见 MODEL_AND_ASSET_INDEX.json；完整代码及环境锁见 CODE_ENV_LOCKS.tar.gz；复跑说明见 README_REPRODUCE.txt。方案与论文文件未修改。</p></html>'''
    atomic_text(out/'RESULTS.html',body)
    instructions=f'''COAD V1 local independent run\nRun root: {WORK}\nData root: /ics/yixuandai/MOTIF-TCGA-DATA/TCGA-COAD\nOutput: {out}\nFinal analysis lock: {WORK}/locks/ANALYSIS_LOCK.json\n\nRead MODEL_AND_ASSET_INDEX.json and verify SHA256 identities before reuse.\nEntry point (from the run root):\n  env/numeric/bin/python code/run_cross_cancer.py status\n  env/numeric/bin/python code/run_cross_cancer.py continue-formal\n  env/numeric/bin/python code/run_cross_cancer.py final-acceptance\n\nVerified per-patient/state/model receipts skip completed work. Do not delete or overwrite committed artifacts. Statistical repairs consume saved responses without refitting or GPU encoding. Code changes after the final seal require an explicit recorded engineering erratum; no test-based method changes.\nDeep dictionary scopes store lossless features.pkl.gz and patch_states.npz, dictionary/input/code identities and regeneration manifests. Rebuild graphs with saved embeddings, support masks, geometry and the same dictionary; do not fit a pooled dictionary. Historical assets are preserved. No patch JPEG collection is required.\nThe environment pins and installed-package records are in CODE_ENV_LOCKS.tar.gz; use the existing numeric/training environments on this machine. No PAAD environment or release is required.\nGPU 0/1 encoder workers are retained until independent acceptance and delivery; final closure is recorded in audit/SESSION_CLOSE.json. A completed continuation does not start new GPU encoding.\nClinical limits: {json.dumps(limitations,ensure_ascii=False)}\nNo manuscript was modified.\n'''
    atomic_text(out/'README_REPRODUCE.txt',instructions)
    final=dict(acceptance,passed=passed,delivery_root=str(out),statistics_receipt=artifact(root/'COMPLETE.json'),model_index=artifact(out/'MODEL_AND_ASSET_INDEX.json'),
               code_environment_archive=artifact(bundle),source_tables_preserved=True,plots_with_source_data=True,at=now())
    atomic_json(out/'FINAL_ACCEPTANCE.json',final)
    paths=[p for p in out.rglob('*') if p.is_file() and 'history' not in p.parts and p!=rp and not p.name.endswith('.pending')]
    result=dict(passed=passed,input=identity,artifacts=[artifact(p) for p in paths],at=now(),scientific_advantage_required=False)
    if passed:atomic_json(rp,result)
    else:atomic_json(out/'DELIVERY_INCOMPLETE.json',result)
    return result
