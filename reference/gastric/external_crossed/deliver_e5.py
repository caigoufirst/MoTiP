"""Seal acceptance, offline results and a light handoff; never edits paper."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import html,zipfile,re

def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    intervals=frame(OUT/'BOOTSTRAP_INTERVALS.tsv');arms=frame(OUT/'ARM_MEANS.tsv');primary=intervals[intervals.endpoint.eq('risk730_abs_0.1pp')]
    main=intervals[intervals.contrast.isin(['D_location_S19','D_location_next','I_location_recipient'])].copy();table(RUN/'PAPER_READY_TABLE.tsv',main)
    text=[]
    text.append('在原有外部239名适用患者及同一冻结主CT模型中，沿用原始位置掩膜和五个S02面积预算，完成位置选择×替换规则四臂交叉消融。S19比较固定接收状态；next比较固定逐patch原始次优状态规则，其实际接收状态组成可随位置选择而不同。面积效率先逐种子按实测最小达标面积计算，再在患者内平均并对239人等权汇总。')
    labels={'D_location_S19':'固定S19时的motif−W位置差异','D_location_next':'固定原始次优状态规则时的motif−W位置差异','I_location_recipient':'位置×替换规则交互'}
    for name in labels:
        r=primary[primary.contrast.eq(name)].iloc[0];text.append(f"0.1个百分点绝对风险响应终点：{labels[name]}为{r.estimate:+.6f}，患者配对bootstrap 97.5%区间[{r.lower:+.6f}, {r.upper:+.6f}]。")
    claim=read(OUT/'CLAIM_MATRIX.json')
    text.append('两项主位置比较的区间下界均大于0，支持在两种替换规则下均有位置规则优势。' if claim['location_advantage_across_both_rules_supported'] else '本次结果未同时满足两项主位置比较区间下界均大于0的支持条件；各项结果按其直接估计与区间分别解释。')
    recipient=[]
    for key,label in [('D_recipient_M','motif位置'),('D_recipient_W','W位置')]:
        row=primary[primary.contrast.eq(key)].iloc[0];recipient.append(f"{label}中，S19相对next规则的效率差为{row.estimate:+.6f}，97.5%区间[{row.lower:+.6f}, {row.upper:+.6f}]")
    text.append('；'.join(recipient)+'。这些替换规则对比为描述性。')
    interaction=primary[primary.contrast.eq('I_location_recipient')].iloc[0]
    if interaction.upper<0:text.append('交互区间位于0以下：motif相对W的位置优势在next规则下更大。')
    elif interaction.lower>0:text.append('交互区间位于0以上：motif相对W的位置优势在S19规则下更大。')
    else:text.append('交互区间包含0，本次估计未确定两种替换规则下位置优势差异的方向，也不能据此认定等效。')
    text.append('两项主位置比较属于本次新增的两比较家族；其余阈值、替换规则和交互区间为描述性。比较共用面积预算上限，各位置路径采用各自真实编辑面积；本研究未采用跨位置严格等实际面积设计。绝对风险响应表示冻结模型敏感性。外部临床项沿用EXT5表格约定，来源语义与医院ID仍未获确认。')
    (RUN/'PAPER_READY_TEXT.txt').write_text('\n\n'.join(text)+'\n')
    plotnames=['D_location_S19','D_location_next','I_location_recipient'];src=primary[primary.contrast.isin(plotnames)].set_index('contrast').loc[plotnames].reset_index();table(RUN/'figures/PRIMARY_CONTRAST_SOURCE.tsv',src)
    aa=arms[arms.endpoint.eq('risk730_abs_0.1pp')].set_index('arm').loc[['M19','Mnext','W19','W']].reset_index();table(RUN/'figures/ARM_MEAN_SOURCE.tsv',aa)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.4,3.3),gridspec_kw={'width_ratios':[1,1.6]})
    ax.bar(aa.arm,aa.E_mean,color=['#165a72','#6798a9','#cc7846','#d6ac80']);ax.set_ylabel('Mean area-efficiency score');ax.set_ylim(0,1);ax.set_title('External 239 | primary endpoint')
    for i,r in enumerate(src.itertuples()):bx.errorbar(r.estimate,2-i,xerr=np.array([[r.estimate-r.lower],[r.upper-r.estimate]]),fmt='o',color='#165a72' if i<2 else '#806483',capsize=3)
    bx.axvline(0,color='#777777',lw=.8);bx.set_yticks([2,1,0],['Location: S19','Location: next','Interaction']);bx.set_xlabel('Paired efficiency difference (97.5% interval)');bx.set_title('Location and replacement rule');fig.tight_layout()
    for suffix in ['png','pdf','svg']:fig.savefig(RUN/'figures'/('CROSSED_ABLATION.'+suffix),dpi=220,bbox_inches='tight')
    plt.close(fig)
    caption='原有外部239名适用患者，同一冻结主CT模型。主终点为|Δrisk730|≥0.1个百分点；效率按五个实测预算点中最小达标实际面积计算，未达标记0。motif三种子先在患者内平均，患者等权；区间为同步患者配对bootstrap 10,000次的97.5%区间。两项位置比较为共同主比较，交互为描述性。各位置使用原路径真实面积，跨位置未严格等面积。'
    (RUN/'figures/CAPTION.txt').write_text(caption+'\n')
    def ht(df):return df.to_html(index=False,border=0,float_format=lambda x:f'{x:.6f}',na_rep='NA',escape=True)
    links=['BOOTSTRAP_INTERVALS.tsv','ARM_MEANS.tsv','PATH_ENDPOINTS.tsv','PATIENT_ARM_ENDPOINTS.tsv','PATIENT_CONTRASTS.tsv','HIT_AND_AREA.tsv','PAIRED_HIT_CATEGORIES.tsv','PAIRED_HIT_PATHS.tsv','AREA_BALANCE.tsv','EXACT_AREA_OVERLAP.tsv','ACTUAL_TRANSITIONS.tsv','ETA_LEDGER.tsv','STATE_INDEX.tsv','HISTORICAL_REPRODUCTION.json','INDEPENDENT_STATISTICS_ACCEPTANCE.json','FINAL_ACCEPTANCE.json','DATASET_MANIFEST.json']
    linkhtml=' '.join(f'<a href="results/{x}">{html.escape(x)}</a>' for x in links)
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>外部239人交叉消融结果</title><style>body{{max-width:1180px;margin:36px auto;padding:0 24px;font:16px/1.65 system-ui;color:#193445}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}}td,th{{padding:6px;border-bottom:1px solid #d7e1e6;text-align:right}}th{{background:#edf3f6}}p{{max-width:1000px}}img{{width:100%}}a{{margin-right:12px;overflow-wrap:anywhere}}.note{{background:#edf3f6;padding:14px}}</style><h1>外部239人：位置选择 × 替换规则</h1>'''
    body+='<h2>两个主位置比较</h2>'+''.join('<p>'+html.escape(t)+'</p>' for t in text[:5])
    body+=ht(primary[primary.contrast.isin(plotnames)][['contrast','estimate','lower','upper','role']])
    body+='<img src="figures/CROSSED_ABLATION.png" alt="四臂效率与主位置比较"><p>'+html.escape(caption)+'</p>'
    body+='<h2>替换规则、交互与四个终点</h2><p>四臂分别为M19（motif→S19）、Mnext（同motif掩膜→原次优状态）、W（W掩膜→原次优状态）、W19（同W掩膜→S19）。W19为本研究构造的交叉臂。</p>'+''.join('<p>'+html.escape(t)+'</p>' for t in text[5:-1])+ht(intervals)+ht(arms)
    body+='<h2>命中与实际面积</h2><p>命中路径的面积汇总仅针对表中命中权重及涉及患者，both_hit面积差为条件性描述。motif每个种子的权重为1/3；每个固定规则下四类权重之和为239。</p>'+ht(frame(OUT/'HIT_AND_AREA.tsv'))+ht(frame(OUT/'PAIRED_HIT_CATEGORIES.tsv'))
    body+='<h2>分析范围</h2><p>'+html.escape(text[-1])+'</p><p class="note">本次为在新增外部交叉臂响应前锁定的后续分析；旧外部M19/W与内部交叉消融结果此前已查看。外部239人不与内部30人合并。未新增患者、编码、拟合、重校准、模型或OS分析。论文未修改。</p>'
    body+='<h2>验收与完整源表</h2><p>3044个新增唯一非零组织状态、9560条查询均完成。独立路径核对所有新增输入、CT前向、统计和恢复；AP规范键每状态每阶固定前三个实例独立检查，全部保存计数及机会数核对并锁定native kernel身份。</p><p>'+linkhtml+'</p><p><a href="README_REPRODUCE.txt">复跑命令</a><a href="PAPER_READY_TABLE.tsv">主文候选表</a><a href="PAPER_READY_TEXT.txt">候选文字</a><a href="EXT_ABL239_HANDOFF.zip">轻量交接包</a></p></html>'
    (RUN/'RESULTS.html').write_text(body)

def main():
    assert read(OUT/'E4_COMPLETE.json')['passed'] and read(OUT/'INDEPENDENT_STATISTICS_ACCEPTANCE.json')['passed']
    checks=[read(OUT/'E5_CASES'/(p+'.json')) for p in PATIENTS];assert all(x['passed'] for x in checks) and sum(x['new_states'] for x in checks)==3044
    for m in read(OUT/'MASK_LOCK.json')['new_unique_states']:
        folder=RUN/'datasets/states'/m['state_id'];verify_receipt(folder);assert read(folder/'INDEPENDENT_ACCEPTANCE.json')['passed']
    budget=read(RUN/'locks/FORWARD_COUNTER.json');assert budget['production']<=3044 and budget['validation']<=5924
    assert budget['successes_by_category'].get('new_production')==3044 and budget['successes_by_category'].get('new_independent')==3044
    assert budget['successes_by_category'].get('original_independent')==239
    full_restores=sum(x['full_restores'] for x in checks)
    assert full_restores<=956 and budget['successes_by_category'].get('restore_production',0)==full_restores and budget['successes_by_category'].get('restore_independent',0)==full_restores
    assert budget['validation']==968+3044+2*full_restores
    for k,v in budget['attempts_by_category'].items():assert v==budget['successes_by_category'].get(k,0),(k,'unresolved model attempt')
    table(OUT/'COMPUTATION_ACCOUNTING.tsv',[dict(category=k,attempts=v,successes=budget['successes_by_category'].get(k,0)) for k,v in budget['attempts_by_category'].items()])
    start=rows(OUT/'PROTECTED_INPUTS_START.tsv')
    if (OUT/'PROTECTED_INHERITED_START.tsv').exists():
        start=list({r['path']:r for r in start+rows(OUT/'PROTECTED_INHERITED_START.tsv')}.values())
    def verify(r):
        assert Path(r['path']).stat().st_size==r['bytes'] and sha(r['path'])==r['sha256'],r['path'];return r
    with ThreadPoolExecutor(max_workers=4) as pool:
        end=[]
        for i,r in enumerate(pool.map(verify,start),1):
            end.append(r)
            if i%5000==0:say('E5_PROTECTION_HASHES',verified=i,total=len(start))
    table(OUT/'PROTECTED_INPUTS_END.tsv',end)
    for name,digest in read(OUT/'CODE_LOCK.json')['scientific_files'].items():assert sha(RUN/'code'/name)==digest
    independent_imports={}
    import ast
    for p in (RUN/'code').glob('independent_*.py'):
        tree=ast.parse(p.read_text());mods=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]+[a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
        assert not any(x in ['runtime','production_e3','statistics_e4','frozen_forward','forward_cache','tissue_engine','measurement'] for x in mods),p
        independent_imports[p.name]=mods
    js(OUT/'INDEPENDENT_CODE_PATHS.json',dict(passed=True,imports=independent_imports,production_prediction_called=False,AP_scope=PLAN['validation']['AP_key_check']))
    claim=read(OUT/'CLAIM_MATRIX.json');historical=read(OUT/'HISTORICAL_REPRODUCTION.json');assert historical['passed']
    acceptance=dict(at=now(),execution_complete=True,independent_validation_passed=True,historical_controls_reproduced=True,location_advantage_S19_supported=claim['location_advantage_S19_supported'],location_advantage_next_supported=claim['location_advantage_next_supported'],location_advantage_across_both_rules_supported=claim['location_advantage_across_both_rules_supported'],n_patients=239,scientific_new_unique_states=3044,W19_new_unique_states=957,Mnext_new_unique_states=2087,logical_queries=9560,paths=1912,path_endpoint_rows=7648,patient_arm_endpoint_rows=3824,patient_contrast_rows=5736,contrast_estimates=24,bootstrap_intervals=24,strict_equal_area_design=False,new_external_crossed_arms=True,newly_recruited_cohort=False,source_semantics_confirmed=False,hospital_cluster_bootstrap=False,new_fits=0,new_WSI_encodings=0,new_OS_analyses=0,paper_modified=False,scientific_supplement_generated=False,protected_files_verified=len(end),budget=budget,independent_AP_scope=PLAN['validation']['AP_key_check'],unique_full_restores=sum(x['full_restores'] for x in checks),engineering_integrity_passed=True,scientific_direction_is_not_acceptance_condition=True,maximum_case_workers=32,numeric_threads_per_worker=1,GPU=0,resource_user_amendment=str(RUN/'protocol/RESOURCE_USER_AMENDMENT.json'))
    js(OUT/'FINAL_ACCEPTANCE.json',acceptance);render()
    command=f"{sys.executable} {RUN}/code/run_ext_abl239.py --stage all --workers 32 --resume"
    actual=f"{sys.executable} {RUN}/code/run_ext_abl239.py --stage all --workers 8 --resume"
    scale=f"{sys.executable} {RUN}/code/scale_e5_workers.py --additional-workers 24"
    fresh=BASE/('paper_external_location_recipient_ABL239_run_replay_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    reproduce='Actual commands used:\n'+f'{sys.executable} {RUN}/code/audit_e0.py\n'+f'{sys.executable} {RUN}/code/run_ext_abl239.py --stage E1 --workers 8 --resume\n'+actual+'\n'+scale+'\n\nResume (verifies state receipts before skipping):\n'+command+'\n\nFresh full numerical rerun in a new isolated namespace (rebuilds all states and resets only the new RUN budget):\n'+f'{sys.executable} {RUN}/code/clone_run.py --destination {fresh} --execute\n\nDependencies: read-only paths/hashes in EXTERNAL_DEPENDENCIES.json and PROTECTED_INPUTS_START.tsv. Environment in results/ENVIRONMENT.json. CPU only, one numerical thread, maximum 32 case workers under the explicit user resource amendment (protocol/RESOURCE_USER_AMENDMENT.json); this run kept 8 active workers and added 24, with per-patient exclusion locks; RAM/disk admission rechecked. All randomness is fixed by plan; bootstrap is the frozen 10000x239 index array. Missing technical output is incomplete/NA. Stop after E5; no paper changes. Full restore products are generated and compared, then reference exact original payloads with per-product receipts. State COMPLETE.json is atomic and hashes all production payloads; independent acceptance is separate.\n'
    (RUN/'README_REPRODUCE.txt').write_text(reproduce);(RUN/'NEXT_EXECUTION.txt').write_text('E0—E5已结束，独立验收及历史对照复现通过。无需自动追加计算；本轮未修改论文。\n')
    # A true output manifest excludes its own recursive identity, the archive,
    # volatile logs, control locks and the final seal, stated explicitly.
    exclusions=['results/DATASET_MANIFEST.json','EXT_ABL239_HANDOFF.zip','results/DELIVERY_HASHES.tsv','results/E5_COMPLETE.json','results/DELIVERY_LINK_CHECK.json']
    external=[{k:r[k] for k in ['path','bytes','sha256','role']} for r in end];js(RUN/'EXTERNAL_DEPENDENCIES.json',dict(files=external,historical_assets_copied=False,all_read_only=True))
    manifest=[]
    for p in sorted(RUN.rglob('*')):
        rel=str(p.relative_to(RUN))
        if not p.is_file() or rel in exclusions or rel.startswith(('logs/','locks/','cache/','checkpoints/')) or rel.endswith('.pending'):continue
        manifest.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    js(OUT/'DATASET_MANIFEST.json',dict(files=manifest,exclusions=exclusions,excluded_prefixes=['logs/','locks/','cache/','checkpoints/'],self_reference_excluded=True,scientific_large_states_included_by_hash=True))
    # Report links are all local and point to actual artifacts.
    broken=[]
    for link in re.findall(r'(?:href|src)="([^"]+)"',(RUN/'RESULTS.html').read_text()):
        if link=='EXT_ABL239_HANDOFF.zip':continue
        if not (RUN/link).exists():broken.append(link)
    assert not broken,broken
    js(OUT/'DELIVERY_LINK_CHECK.json',dict(passed=True,broken=broken))
    with zipfile.ZipFile(RUN/'EXT_ABL239_HANDOFF.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(RUN.rglob('*')):
            if not p.is_file():continue
            rel=str(p.relative_to(RUN))
            if rel.startswith(('datasets/','cache/','logs/','locks/','checkpoints/','plan/EXT_ABL239_PLAN.zip')) or rel=='EXT_ABL239_HANDOFF.zip':continue
            if p.stat().st_size<=40_000_000:z.write(p,rel)
    table(OUT/'DELIVERY_HASHES.tsv',[dict(path=str(p.relative_to(RUN)),bytes=p.stat().st_size,sha256=sha(p)) for p in [RUN/'RESULTS.html',OUT/'FINAL_ACCEPTANCE.json',OUT/'DATASET_MANIFEST.json',RUN/'EXTERNAL_DEPENDENCIES.json',RUN/'README_REPRODUCE.txt',RUN/'PAPER_READY_TABLE.tsv',RUN/'PAPER_READY_TEXT.txt',RUN/'EXT_ABL239_HANDOFF.zip']])
    js(OUT/'E5_COMPLETE.json',dict(passed=True,at=now(),execution_complete=True,independent_validation_passed=True,historical_controls_reproduced=True,paper_modified=False,delivery_hashes_sha256=sha(OUT/'DELIVERY_HASHES.tsv')));say('E5_COMPLETE',run=str(RUN))
if __name__=='__main__':main()
