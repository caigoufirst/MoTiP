"""Descriptive full-development tissue maps after all prediction rules and fits are frozen."""
from runtime import *
from representations import Store,np
from roles import nearest
import html

def create_atlas(d):
    out=ROOT/'results/atlas';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return
    assert all((ROOT/'results'/stage/'complete.json').exists() for stage in ['PT1','PT2','PT3'])
    store=Store(d.patients.index);tr=np.arange(len(d.y));store.module(tr,'ROLE_MT')
    scope=store.scope(tr);value=store.cache[scope,'ROLE_MT'];eco=store.ecotype(tr,value,scope)
    role=undump(value['role_dictionary_path']);module=undump(value['dictionary_path'])
    colors=['#457b9d','#e76f51','#2a9d8f','#e9c46a','#8a5a9e','#d17a9b','#588157','#bc6c25','#7d8597']
    representatives=[];matrix=np.sqrt(np.array([v['R'] for v in value['measurements']]))
    import pandas as pd
    df=pd.DataFrame({'patient_id':d.patients.index,'ecotype':['E'+str(v+1).zfill(2) for v in eco['assignment']], 'source_id':d.sites})
    for i,k in enumerate(module['module_keys']):df[k]=[v['R'][i] for v in value['measurements']]
    df.to_csv(out/'patient_ecotypes_and_module_R.tsv',sep='\t',index=False)
    from atlas_clinical import associations
    association_results=associations(d,eco['assignment'],out)
    for k in range(eco['k']):
        members=np.flatnonzero(eco['assignment']==k);dist=np.sum((matrix[members]-eco['centers'][k])**2,axis=1)
        row=int(members[np.argmin(dist)]);raw=store.raw[row];mm=value['measurements'][row]
        coords=(raw['window_indices']*448).astype(float);low=coords.min(0)-224;high=coords.max(0)+224
        span=high-low;scale=min(900/max(span[0],1),680/max(span[1],1));xy=(coords-low)*scale+40
        width=span[0]*scale+80;height=span[1]*scale+130
        svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.1f} {height:.1f}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="20" y="25" font-size="16" font-family="sans-serif">E{k+1:02d} · {html.escape(raw["patient"])} · descriptive tissue window graph</text>']
        for a,b in raw['W_edges']:
            x,y=xy[a]+[0,30];xx,yy=xy[b]+[0,30]
            svg.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" stroke="#b5b5b5" stroke-width="0.5"/>')
        for i,(x,y) in enumerate(xy):
            radius=np.sqrt(raw['window_area_um2'][i]/np.pi)*scale*.65;color=colors[int(mm['assigned'][i])%len(colors)]
            svg.append(f'<circle cx="{x:.2f}" cy="{y+30:.2f}" r="{max(radius,.3):.2f}" fill="{color}"><title>window {tuple(raw["window_indices"][i])}; D={raw["window_area_um2"][i]} um2; {html.escape(module["module_keys"][int(mm["assigned"][i])])}</title></circle>')
        svg.append(f'<text x="20" y="{height-20:.1f}" font-size="11" font-family="sans-serif">Circle area encodes exact D area; circles are not tissue boundaries. Edges are exact-D window adjacency.</text></svg>')
        path=out/f'E{k+1:02d}_{raw["patient"]}.svg';path.write_text('\n'.join(svg))
        representatives.append(dict(ecotype=f'E{k+1:02d}',patient=raw['patient'],members=len(members),path=str(path),selection='nearest training centroid; no outcome criterion'))
    info=dict(label='atlas_descriptive_full_development',patients=345,scope=scope,ecotype_count=eco['k'],
        role_counts=[m['k'] for m in role['models']],module_count=module['selected_k'],representatives=representatives,
        prediction_use=False,outcome_used_for_dictionary_or_representatives=False,coordinates_and_tissue_graph_only=True,
        clinical_association_results=association_results,survival_hypothesis_tests=False,neutral_ecotype_names=True)
    write(out/'dictionary.json',info)
    lines=['# 描述性全开发组织生态图册','',
        '本图册在全部预测与评价规则冻结后，用原345名开发患者的组织图像量另拟合联合角色、模块和生态型。标签为 atlas_descriptive_full_development。它不进入OOF、调参或预测字典。',
        '',f'生态型数：{eco["k"]}；联合角色数（按S）：{info["role_counts"]}；活跃模块数：{module["selected_k"]}。',
        '', '每类代表患者按训练中心距离选定，未使用结局。圆面积编码窗口内真实D面积，圆本身不是组织边界；线表示真实D支持的窗口邻接。未重新提取H&E或UNI。']
    for item in representatives:lines+=['',f'- [{item["ecotype"]}：{item["patient"]}]({Path(item["path"]).name})，本类{item["members"]}人。']
    lines+=['','此处保留中性编号，未经病理学验证；未混合未对齐的外折生态型标签。',
        '', '描述性临床关联固定为年龄、性别和AJCC分期，见clinical_associations.tsv及clinical_descriptive.tsv。年龄比较秩的组间离差，分类变量比较Pearson统计量；均以2000次固定种子标签置换计算p并在三个预定检验内BH校正。缺失只从对应描述性检验中排除，不改变预测队列。',
        '', '同一全开发字典的探索性KM坐标见exploratory_KM_coordinates.tsv，不进行生存显著性选型、命名或阈值搜索，不能视为独立验证。']
    (out/'ATLAS.md').write_text('\n'.join(lines)+'\n');write(out/'complete.json',dict(status='complete',**info))
