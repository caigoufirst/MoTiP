"""Final documentation and a fold-level model registry; no new model selection."""
import followup as f
from followup import np,pd,ROOT,e
from report import gate
import shutil


def main():
    f.pin(56); f.verify()
    audit=f.read(ROOT/'results/run_audit.json'); assert audit['status']=='passed'
    assert f.read(ROOT/'results/metrics_audit.json')['status']=='passed'
    assert f.read(ROOT/'results/latest_replay.json')['status']=='passed'
    assert f.read(ROOT/'handoff/crossfit_check.json')['status']=='passed'
    combined=ROOT/'results/combined'; dest=ROOT/'handoff'; dest.mkdir(exist_ok=True)
    dev=pd.read_csv(combined/'development/performance.tsv',sep='\t').set_index('model')
    src=pd.read_csv(combined/'source/performance.tsv',sep='\t').set_index('model')
    dd=pd.read_csv(combined/'development/paired_deltas.tsv',sep='\t').set_index('comparison')
    ds=pd.read_csv(combined/'source/paired_deltas.tsv',sep='\t').set_index('comparison')
    models=[k+'_'+p for k in ['T','CT'] for p in ['A_SELECT','A_NEW','B_TOP2','B_NEAR']]
    sens=pd.read_csv(combined/'inner_split_sensitivity.tsv',sep='\t')
    decisions=[]
    for model in models:
        kind='CT' if model.startswith('CT_') else 'T'
        q=sens[sens.model==model]
        robust=bool((q.delta_anchor>0).all())
        records={ref:gate(dev,src,dd,ds,model,ref) for ref in [f.ANCHORS[kind],f.LATEST[kind],f.RETAINED[kind]]}
        decisions.append(dict(model=model,patient_C=float(dev.loc[model,'C']),source_C=float(src.loc[model,'C']),
            gates=records,all_three_inner_settings_positive_both_evaluations=robust,
            formally_adopted=False))
    assert not any(q['gates'][f.ANCHORS['CT' if q['model'].startswith('CT_') else 'T']]['passed'] for q in decisions)
    f.write(combined/'adoption_decision.json',dict(procedures=decisions,formal_adoption=False,strict_validation=False,
        historical_latest_unchanged=f.LATEST,reason='No prespecified procedure has stable extra gain over the selected anchors and the retained references.'))
    registry=dict(anchors=f.ANCHORS,retained=f.RETAINED,latest=f.LATEST,configurations=f.CONFIGS,
        original_pools=f.ORIGINAL,expanded_pools=f.POOLS,new_only_pools=f.NEW,
        near_threshold=.005,average_space='survival probability',outer_seed_fixed_across_settings=True,
        primary_inner_setting=0,source_code=str(ROOT/'followup.py'),fit_api=str(ROOT/'reuse.py'),
        predictions=str(dest/'OOF_predictions.parquet'),folds={},formal_adoption=False,strict_validation=False)
    selections=[]
    for slot,spec in enumerate(f.read(ROOT/'protocol/registration.json')['splits']):
        name=e.original.folder(spec); base=ROOT/'folds'/name
        record=dict(slot=slot,evaluation=spec['evaluation'],training_rows=spec['train'],test_rows=spec['test'],
                    outer_fit_seed=f.base_seed(slot)+9,settings={})
        for setting,batches in [(0,['A','B']),(1,['C']),(2,['C'])]:
            result={}
            for batch in batches:
                ch=f.read(base/('seed'+str(setting))/batch/'selected.json')
                for model,value in ch.items():
                    kind=model.split('_',1)[0]
                    result[model]=dict(value,models={key:dict(path=str(base/'outer'/kind/'models'/(key+'.pkl')),
                        sha256=f.sha(base/'outer'/kind/'models'/(key+'.pkl'))) for key in value['weights']})
                    for key,w in value['weights'].items():
                        c=f.CONFIGS[key]
                        selections.append(dict(slot=slot,fold=name,evaluation=spec['evaluation'],setting=setting,model=model,
                            candidate=key,weight=w,rank=c['rank'],ridge=c['lam'],generator_lambda=c.get('generator_lambda'),
                            local_absolute_penalty=c.get('generator_lambda',0)*c.get('rho',0)))
            record['settings'][str(setting)]=result
        registry['folds'][name]=record
    f.write(dest/'model_registry.json',registry)
    pd.DataFrame(selections).to_csv(combined/'selected_candidates.tsv',sep='\t',index=False)
    shutil.copyfile(combined/'OOF_predictions.parquet',dest/'OOF_predictions.parquet')
    old_pred=pd.read_parquet(dest/'OOF_predictions.parquet')
    old_pred[old_pred.model.isin(list(f.ANCHORS.values())+list(f.LATEST.values()))].to_parquet(dest/'frozen_reference_predictions.parquet',index=False)
    # The older latest models are unchanged and are addressed through their
    # original complete-procedure implementations, not flattened into a new fit.
    f.write(dest/'historical_latest.json',dict(
        T_A_D500=dict(patient_C=float(dev.loc['T_A_D500','C']),source_C=float(src.loc['T_A_D500','C']),
            implementation=str(f.CONTEXT/'experiment.py'),configurations=str(f.CONTEXT/'protocol/candidates.json'),
            fold_directory=str(f.CONTEXT/'folds'),training_offset_algorithm='T_PEAK_GROUP',
            description='D500 context-density addition with training-only OFF/lambda selection on complete T_PEAK_GROUP crossfits'),
        CT_WEAK_LOCAL_ON=dict(patient_C=float(dev.loc['CT_WEAK_LOCAL_ON','C']),source_C=float(src.loc['CT_WEAK_LOCAL_ON','C']),
            implementation=str(f.OLD/'peak_experiment.py'),configuration_constant='WEAK_CONFIGS',fold_directory=str(f.OLD/'folds'),
            description='16 weak-global, independently shrunk local tissue generators and clinical offset fusion; forced ON family')))
    lines=['# 组织高点后续优化：完整结果','',
        '本轮完成有限弱正则延伸、候选平均及两组替代内层划分复核。没有流程通过预设稳定增益门，也没有更新历史患者最高点。', '',
        '本轮选择 M0_REG_ON=0.630092、M1_AREA_LOCAL_ON=0.666489 作为较简洁的优化起点。T_A_D500=0.631757、CT_WEAK_LOCAL_ON=0.669177 始终同时作为最新探索最高点对照，未把超过较早起点称为超过最新最高点。', '',
        '## 原内层划分主分析', '',
        '| 流程 | 患者C | 对所选起点ΔC | 患者95%配对区间 | 改善重复 | 来源C | 来源ΔC |',
        '|---|---:|---:|---|---:|---:|---:|']
    for m in models:
        kind='CT' if m.startswith('CT_') else 'T'; ref=f.ANCHORS[kind]; a=dd.loc[m+'-'+ref]; b=ds.loc[m+'-'+ref]
        lines.append(f'| {m} | {dev.loc[m,"C"]:.6f} | {a.delta_C:+.6f} | [{a.CI_low:+.6f}, {a.CI_high:+.6f}] | {int(a.positive_repeats)}/5 | {src.loc[m,"C"]:.6f} | {b.delta_C:+.6f} |')
    lines+=['', 'A_SELECT保留原候选，A_NEW强制新正则范围；B_TOP2为内层前两名平均，B_NEAR为距内层最好C不超过.005的候选平均。候选与规则在查看新外层分数前冻结。', '',
        '主分析中临床强制弱正则 CT_A_NEW=0.667898，比所选起点高0.001409，但区间跨0、只有3/5重复改善；来源下降0.003903。相对最新 CT_WEAK_LOCAL_ON，患者ΔC=-0.001279，来源ΔC=-0.002144，后者区间[-0.005375,-0.000524]。这不支持进一步无条件减弱正则。', '',
        'motif-only全部新流程低于所选起点和最新最高点；候选平均也没有改善。失败结果、全部内层分数和外层模型均保留。', '',
        '## 内层划分敏感性', '', '| 流程 | 原划分患者C | 替代1患者C | 替代2患者C | 原划分来源C | 替代1来源C | 替代2来源C |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for m in ['T_ORIGINAL',*models[:4],'CT_ORIGINAL',*models[4:]]:
        q=sens[sens.model==m].set_index(['evaluation','setting'])
        values=[q.loc[(ev,s),'C'] for ev in ['development','source'] for s in [0,1,2]]
        lines.append('| '+m+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines+=['','三种设置共享完全相同的外层成员及外层全量拟合seed，仅改变内层选参划分及其子模型种子。它们不是独立队列或完整训练重复，不能作为独立样本合并推断。主分析仍是原划分，不挑选最佳seed。', '',
        'CT_A_NEW相对各设置自己的原候选流程，患者ΔC依次为+0.001409/+0.001526/+0.000215，但来源ΔC依次为-0.003903/-0.013011/-0.006242，显示稳定的来源取舍。CT_A_SELECT在三种设置的患者效应改变方向；来源提升在替代1中与原候选流程完全相同，不能把该设置的来源高分全部归功于新增弱正则。', '',
        '## 评估与审计','',
        '345人、134事件、25患者外折、5来源外折、730天Uno C、12个原时间点。每次重复先合并五折OOF计算C，再平均五次。患者2000次配对bootstrap共享跨重复患者权重；来源按TSS整组抽样。Brier/IBS、逐外折C及来源内/跨来源配对分解均另存。', '',
        f'递归审计共重放{sum(q["replayed_models"] for q in audit["folds"]):,}个模型记录、复算{sum(q["inner_scores"] for q in audit["folds"]):,}个内层分数和{sum(q["outer_predictions"] for q in audit["folds"]):,}组外层预测；预测最大误差{max(q["max_replay_error"] for q in audit["folds"]):.3g}，独立Breslow最大误差{max(q["max_Breslow_error"] for q in audit["folds"]):.3g}，最大Cox梯度{max(q["max_gradient"] for q in audit["folds"]):.3g}。', '',
        '训练、子训练、交叉拟合和留出成员逐层核验；临床与组织生成器的训练OOF风险独立重放。新拟合通过留出结局扰动不变性和训练预处理重算。19项直接输入与历史登记哈希一致。两个最新历史最高点的60组外折预测也从原层级和背景密度输入重构通过。一次审计器兼容修复支持旧临床缓存的model_file字段，未改实验代码、参数、预测或指标，原报错保留。', '',
        '稳定门要求相对起点及保留基线的患者/来源ΔC区间下限均>0、至少4/5重复改善、两种评估Brier/IBS均不劣；没有新流程通过。另列相对最新最高点的同样检查，没有通过者。多轮使用同一队列及共享P356表示的限制仍在；条件区间不覆盖历史搜索和全流程重训不确定性。formal_adoption=false、strict_validation=false。', '',
        '## 复用文件','',
        '- `PLAN.md`、`protocol/registration.json`：冻结候选、全部划分和种子。',
        '- `results/seed0/A/REPORT.md`、`results/seed0/B/REPORT.md`、`results/seed1/C/REPORT.md`、`results/seed2/C/REPORT.md`：每批完整配对结果。',
        '- `results/combined/`：患者/来源指标、配对区间、逐外折诊断、内层敏感性和选择记录。',
        '- `handoff/model_registry.json`、`handoff/OOF_predictions.parquet`、`HANDOFF.md`：模型索引、可复用预测和融合交接。',
        '- `results/run_audit.json`、`results/metrics_audit.json`：数值、成员、选择与指标审计。', '',
        '- `results/combined/paired_gain_comparison.pdf`：主要配对增益及条件区间图。', '',
        '全部历史资产只读，细胞融合计划未修改，没有终止、重启或更改细胞任务。']
    (ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'INTERPRETATION.md').write_text('''# 本轮证据与下一步取舍

本轮未产生新的最高点或稳定改进。保留较简洁的两个优化起点，也保留历史最新最高点供后续细胞融合公平对照；不采用任何新增流程替换它们。

motif-only进一步放弱全局ridge后患者和来源表现都没有稳定收益，强制新范围更差。原划分30外折的完整选择中，26折仍选择λ=.003，3折为.001、1折为.0003。当前证据反对继续只向更弱方向扩网格，不能据此证明整个组织表示已达到理论上限。

临床融合的强制弱全局模型有轻微患者信号，但相对每个内层设置自己的原流程，三种设置的来源结果均下降；主设置相对最新0.669177模型的来源差异区间整体为负。患者增益与来源泛化存在取舍，不能只保留患者分数。

候选平均保留完整训练集，避开了既有bootstrap训练中独立患者减少的问题；仍未改善主分析。它说明本次两种固定平均规则无效，不足以否定全部集成方法。由于候选池中较弱模型也可能进入平均，不能把“减少选参波动”自动当成“提升预测准确性”。

原临床起点本身在三种内层划分下患者C为0.666489/0.662615/0.668527，来源C为0.644009/0.652875/0.647655。部分看似新增方法的来源高分可以由原候选不同选择复现。因此把三个设置的最高值挑出来不构成优化成功。

本轮没有充分依据调整G20、区域图或motif定义。区域与质点的既有对照也未支持切换到质点表示。后续若继续研究组织模型，需先提出能解释现有患者/来源取舍的新假设，并在登记后检验；继续扩大同类ridge或平均阈值网格的优先级低。新一轮独立患者/来源验证可提高结论可信度，当前文件不能替代它。

细胞融合阶段应把组织算法视为完整训练流程，在每个当前训练集内重新生成合法交叉拟合风险；不能将这轮全队列OOF表当成所有嵌套层级通用的训练特征。本轮仅提供复用入口与核验数据，不修改现有细胞计划。
''')
    (ROOT/'HANDOFF.md').write_text('''# 组织模型复用交接

本轮无新模型晋级。最新探索最高点仍为 T_A_D500=0.6317571244840607、CT_WEAK_LOCAL_ON=0.6691769496250055；较简洁的优化起点 M0_REG_ON=0.6300918236324731、M1_AREA_LOCAL_ON=0.6664894335312084 及保留基线原样保留。不能把本轮CT_A_NEW=0.667898称为超过最新0.669177。

## 入口

- `handoff/model_registry.json`：本轮两个起点、所有新流程、三种内层设置、30个外折的候选权重、配置、成员、模型路径与哈希。
- `handoff/OOF_predictions.parquet`：原内层划分的全部旧/新模型逐患者预测。匹配键为evaluation、repeat、fold、row_index；patient_id可用于与其他模块校对。保留12时间点生存概率、risk_tau、删失权重及指标分量。
- `handoff/frozen_reference_predictions.parquet`：两个本轮起点及两个历史最新最高点的精确旧预测。
- `handoff/historical_latest.json`：最新两高点原实现、候选和模型目录，不覆盖历史实现。
- `results/combined/inner_split_sensitivity.tsv`：三个固定内层设置的全部结果；不选择最佳seed。

## 重跑与新嵌套训练

运行环境：`/data/yixuandai/project/envs/contextmotifsurv-migrated-v1/bin/python`；设置PYTHONDONTWRITEBYTECODE=1、PYTHONNOUSERSITE=1。`followup.py run 0 A`、`followup.py run 0 B`、`followup.py run 1 C`、`followup.py run 2 C`可从保存结果恢复；已有科学源码哈希冻结。

`reuse.fit_node`在明确给定的训练/留出成员中执行整套候选拟合和内层选择，再按固定规则预测。复现本轮原外折时传入registration.json中的原inner splits；子fit seed为原base seed+i，外层fit seed为base seed+9，患者评估使用对应COND/prepared缓存。`reuse.check_reuse`对T和CT的r0_f0主选择流程检查过，重放误差为0。

用于后续细胞融合时，调用`reuse.crossfit_node`或等价完整嵌套流程：每个子训练集必须重新选择该组织算法的参数；子模型、预处理和选参都不得看到当前留出者结局。跨来源场景传入source_validation=True并保留已登记第一层来源划分，深层患者划分继承所有祖先排除成员。该接口只写本轮目录下调用者指定的子目录，不触碰细胞目录。已对r0_f0的T和CT分别实际执行276名训练患者的三折完整算法交叉拟合，每个子训练集重新选参；成员隔离及独立预测重放通过。见handoff/crossfit_check.json。

上述复用API实现的是本轮ORIGINAL/A_SELECT/A_NEW/B_TOP2/B_NEAR。T_A_D500完整骨架含T_PEAK_GROUP选参和D500层，须复用其原context/backbones流程并在新的训练节点合法重选；不可用本轮较简单的T_ORIGINAL冒充它。CT_WEAK_LOCAL_ON的16个候选已在本轮配置字典中，复用时保持该16候选强制ON选择范围；不能替换成48候选A_SELECT后仍沿用旧名称。

当前OOF表只可直接用于保持相同外层划分的性能对照。后续融合训练需要对应当前训练节点的交叉拟合风险，不能直接消费全队列全局OOF作为所有嵌套层级的offset。新的细胞融合计划、进程及对照指针均未被本轮修改。

所有结果仍属开发性分析，formal_adoption=false、strict_validation=false。完整失败结果及审计修复记录见RESULTS.md和protocol/audit_compatibility.json。
''')
    manifest={str(p.relative_to(ROOT)):f.sha(p) for p in [ROOT/'PLAN.md',ROOT/'RESULTS.md',ROOT/'INTERPRETATION.md',ROOT/'HANDOFF.md',
        ROOT/'protocol/registration.json',ROOT/'protocol/code_freeze.json',dest/'model_registry.json',dest/'OOF_predictions.parquet',dest/'historical_latest.json',
        ROOT/'results/run_audit.json',ROOT/'results/metrics_audit.json',ROOT/'results/latest_replay.json',ROOT/'reuse.py',
        dest/'reuse_check.json',dest/'crossfit_check.json',ROOT/'results/combined/paired_gain_comparison.pdf']}
    f.write(ROOT/'DELIVERY_RECEIPT.json',dict(status='complete',files=manifest,formal_adoption=False,strict_validation=False))
    f.write(ROOT/'FINAL_STATUS.json',dict(status='complete',primary_batches=['A','B'],inner_settings=[0,1,2],
        outer_folds_per_setting=30,stable_new_procedures=[],new_patient_highest=False,latest_preserved=f.LATEST,
        cell_plan_modified=False,cell_processes_signaled=False,formal_adoption=False,strict_validation=False,UTC=e.original.now()))
    print('DELIVERY COMPLETE',flush=True)


if __name__=='__main__':
    main()
