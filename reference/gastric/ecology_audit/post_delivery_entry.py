"""Export neutral atlas coordinates and label exploratory maxima after all fixed analyses."""
from runtime import *
pin(32);protect()
import csv,numpy as np

def main():
    assert read(ROOT/'results/final_integrity_verification.json')['status']=='passed'
    root=ROOT/'results';rows=list(csv.DictReader((root/'cumulative_cindex.tsv').open(),delimiter='\t'))
    registration=list(csv.DictReader((ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv').open(),delimiter='\t'))
    input_rows=[]
    for r in registration:
        input_rows.append(dict(model_id=r['model_id'],stage=r['stage'],branch=r['branch'],role=r['role'],
            backbone_id=r['backbone_id'],declared_new_blocks=r['blocks'],
            implementation_new_blocks=r['blocks'].replace('MEM1_','ROLE_'),selection=r['selection'],
            clinical_inputs='original age|sex|AJCC processing' if r['branch'] in ['CT','clinical'] else 'none',
            representation='developmental_shared_tissue_representation',
            source_identity='original frozen pure-tissue registry' if r['branch']!='clinical' else 'original clinical P0',
            selected_blocks_and_coefficients='models/model_index.json -> per-fold selection.json' if r['role']=='new_procedure' else 'frozen reference predictions and original model registry'))
    with (root/'model_input_manifest.tsv').open('w') as h:
        writer=csv.DictWriter(h,fieldnames=list(input_rows[0]),delimiter='\t');writer.writeheader();writer.writerows(input_rows)
    for stage in ['PT0','PT1','PT2','PT3']:
        p=root/(stage+'_REPORT.md');s=p.read_text()
        if 'model_input_manifest.tsv' not in s:
            s+='\n各模型的基座、候选新增块及临床输入见[模型输入映射](model_input_manifest.tsv)。新增块均为组织输入；逐折实际OFF选择、生成器与融合系数见models/model_index.json指向的selection.json。\n'
            if stage in ['PT1','PT2']:
                s+='\n本批性能表保留交付时点快照；后续批次模型在当时尚未计算的跨批比较可显示null。最终完整跨批结果见[累计C](cumulative_cindex.tsv)与[配对差表](paired_deltas.tsv)。\n'
            p.write_text(s)
    peaks=[]
    for branch in ['T','CT']:
        candidates=[r for r in rows if r['branch']==branch and r['role']=='new_procedure']
        for evaluation in ['patient','source']:
            best=max(float(r[evaluation+'_C']) for r in candidates)
            for r in candidates:
                if abs(float(r[evaluation+'_C'])-best)<=1e-10:
                    peaks.append(dict(branch=branch,criterion=evaluation+'_C',model=r['model_id'],
                        patient_C=float(r['patient_C']),source_C=float(r['source_C']),status='exploratory_point_maximum_only'))
    with (root/'exploratory_peaks.tsv').open('w') as h:
        writer=csv.DictWriter(h,fieldnames=list(peaks[0]),delimiter='\t');writer.writeheader();writer.writerows(peaks)
    write(root/'exploratory_peaks.json',dict(points=peaks,used_for_new_candidates=False,adoption=False,PT4_started=False))
    atlas=root/'atlas';info=read(atlas/'dictionary.json');features=undump(ROOT/'representations'/info['scope']/'ROLE_MT/features.pkl')
    dictionary=undump(features['dictionary_path']);patients=read(ROOT/'features/raw_measurement_manifest.json')['patients']
    window_rows=[];edge_rows=[]
    for representative in info['representatives']:
        patient=representative['patient'];index=patients.index(patient);raw=undump(ROOT/'features/patients'/patient/'raw.pkl');mm=features['measurements'][index]
        for i,(a,b) in enumerate(raw['window_indices']):
            module=int(mm['assigned'][i]);g=mm['window_soft_scores'][i]
            window_rows.append(dict(patient_id=patient,ecotype=representative['ecotype'],window_id=i,window_i=int(a),window_j=int(b),
                x0_um=-112+448*int(a),y0_um=-112+448*int(b),x1_um=336+448*int(a),y1_um=336+448*int(b),
                center_x_um=112+448*int(a),center_y_um=112+448*int(b),D_area_um2=float(raw['window_area_um2'][i]),
                module=dictionary['module_keys'][module],module_soft_score=float(g[module]),tied=bool(np.sum(g>=g.max()-1e-12)>1)))
        for a,b in raw['W_edges']:edge_rows.append(dict(patient_id=patient,window_a=int(a),window_b=int(b),W=1))
    for name,data in [('representative_window_coordinates.tsv',window_rows),('representative_W_edges.tsv',edge_rows)]:
        with (atlas/name).open('w') as h:
            columns=list(data[0]) if data else ['patient_id','window_a','window_b','W']
            writer=csv.DictWriter(h,fieldnames=columns,delimiter='\t');writer.writeheader();writer.writerows(data)
    p=atlas/'ATLAS.md';s=p.read_text();s+='\n代表性窗口的绝对μm坐标、真实D面积、模块标签及W边分别见representative_window_coordinates.tsv和representative_W_edges.tsv；网格原点为(-112,-112)μm。\n';p.write_text(s)
    p=root/'PT3_REPORT.md';s=p.read_text();s+='\n三个空间Null只改变窗口W，保留窗内组成、真实面积、物理footprint及原parent C/P和motif。全部真实−Null差均保留；三次结果不用于正式置换P值，也不以最弱Null替代全报告。未通过稳定性门槛不能解释为空间作用不存在。\n'
    from collections import Counter
    diagnostics=list(csv.DictReader((root/'PT3/block_diagnostics.tsv').open(),delimiter='\t'))
    indicator_only=Counter(r['block'] for r in diagnostics if r['measurement_only']=='True')
    s+='\n通用measurement_only字段逐块计数为：'+', '.join(f'{k}={v}' for k,v in sorted(indicator_only.items()))+'。其中ECOTYPE是方案规定的one-hot编码，并非缺失测量；其余记录来自Null的R/SPACE。没有D块只剩测量指示，不能把这个通用字段的总数当作密度退化次数。\n'
    if (ROOT/'protocol/active_null_acceleration.json').exists():s+='\nNull连通性计算使用逐边等价加速，固定随机流、接受／拒绝决定、最终边和交换统计保持。完整345例×3基种子共6486项核验，以及9项包装器核验见audit/null_kernel_equivalence.json和audit/null_adapter_verification.json。\n'
    if (ROOT/'protocol/PT3_resume_20261009.json').exists():s+='\n原控制进程曾退出，未留下异常或最终完成回执，退出原因未确认。核验活动源码全部一致后，保留17个完成折和已原子提交缓存，用同版入口续跑；没有改动科学候选、种子、划分或评价口径。现场与续跑登记见[同版恢复记录](../protocol/PT3_resume_20261009.json)。\n'
    p.write_text(s)
    p=root/'DELIVERY.md';s=p.read_text();s+='\n## 探索性点估计高点\n\n以下为84个登记新流程的事后描述性排序，不构成稳定增益、正式采用或扩大候选的依据。全部流程与负结果仍在累计表中。\n\n| 路线 | 排序指标 | 模型 | 患者C | 来源C |\n|---|---|---|---:|---:|\n'
    for r in peaks:s+=f"| {r['branch']} | {r['criterion']} | {r['model']} | {r['patient_C']:.6f} | {r['source_C']:.6f} |\n"
    s+='\n预定后续PT4设计仍为原基座对固定JOINT；本轮未启动。最终数据、训练排除、完整算法子节点重选及OFF回放核验见final_integrity_verification.json。\n'
    for stage in ['PT1','PT2','PT3']:
        figure=root/stage/'paired_gain_vs_backbone.pdf'
        if figure.exists():s+=f'\n- [{stage}全部流程相对基座的配对增益图]({stage}/paired_gain_vs_backbone.pdf)\n'
    s+='\n- [描述性全开发组织图册](atlas/ATLAS.md)，包括中性生态型、代表性组织图、绝对坐标、预定临床描述和探索性KM坐标。\n'
    s+='\n- 每批报告：[PT0](PT0_REPORT.md)、[PT1](PT1_REPORT.md)、[PT2](PT2_REPORT.md)、[PT3](PT3_REPORT.md)。\n'
    s+='\n- 全量结果：[累计C](cumulative_cindex.tsv)、[预定配对差与稳定性](paired_deltas.tsv)、[各重复结果](repeat_cindex.tsv)、[来源结果](source_performance.tsv)、[模型输入](model_input_manifest.tsv)。\n'
    s+='\n- 复用入口：[模型及合法缓存索引](../models/model_index.json)、[训练范围字典索引](../representations/dictionary_index.json)、[最终完整性核验](final_integrity_verification.json)。\n'
    p.write_text(s)
    status=read(ROOT/'FINAL_STATUS.json');status['integrity_verification']=str(root/'final_integrity_verification.json');status['exploratory_maxima']=peaks
    status['atlas_coordinates']=str(atlas/'representative_window_coordinates.tsv');write(ROOT/'FINAL_STATUS.json',status)
    print('POST_DELIVERY_EXPORTS_COMPLETE',len(window_rows),len(edge_rows),len(peaks),flush=True)

if __name__=='__main__':main()
