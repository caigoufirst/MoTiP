"""Complete inspectable catalogue and source-denominator accounting."""
from collections import Counter
import html,json,sqlite3,os
from pathlib import Path
import pandas as pd
import numpy as np
from . import common as c
from .compact import CompactReader,VIEWS
from .atlas import page

def _browser(title,columns,data,lead):
 # Local self-contained data; no network/CDN and no file:// fetch needed.
 encoded=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
 body=lead+'<p><input id="q" placeholder="搜索具体type、患者、locus或S编码"><button id="prev">上一页</button> <button id="next">下一页</button> <span id="count"></span></p><table><thead><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in columns)+'</tr></thead><tbody id="rows"></tbody></table>'
 body+='<script>const data='+encoded+';let offset=0;const size=100;function draw(){const needle=document.getElementById("q").value.toLowerCase();const selected=data.filter(r=>r.join(" ").toLowerCase().includes(needle));offset=Math.min(offset,Math.max(0,Math.floor((selected.length-1)/size)*size));const body=document.getElementById("rows");body.replaceChildren();for(const row of selected.slice(offset,offset+size)){const tr=document.createElement("tr");for(const value of row){const td=document.createElement("td");td.textContent=value;tr.appendChild(td)}body.appendChild(tr)}document.getElementById("count").textContent=selected.length+" 项；当前 "+(offset+1)+"–"+Math.min(offset+size,selected.length)}document.getElementById("q").oninput=()=>{offset=0;draw()};document.getElementById("prev").onclick=()=>{offset=Math.max(0,offset-size);draw()};document.getElementById("next").onclick=()=>{offset+=size;draw()};draw();</script>'
 return page(title,body)

def build_catalogue():
 c.check_lock();out=c.RESULT/'catalogue';out.mkdir(exist_ok=True)
 pending=out/'catalogue.pending.sqlite'
 if pending.exists():pending.unlink()
 con=sqlite3.connect(pending)
 con.executescript('CREATE TABLE types(type_numeric INTEGER PRIMARY KEY,type_key TEXT UNIQUE,view TEXT,node_count INTEGER,shape TEXT,canonical_json TEXT);CREATE TABLE loci(patient_id TEXT,wsi_id TEXT,locus_id INTEGER,locus_key TEXT,type_numeric INTEGER,parents_json TEXT,relation_map_json TEXT,window_count INTEGER,footprint_area_px INTEGER,footprint_components INTEGER,bbox_px_json TEXT,source_shard TEXT,PRIMARY KEY(wsi_id,locus_id));CREATE INDEX loci_type ON loci(type_numeric);CREATE UNIQUE INDEX loci_key ON loci(locus_key);CREATE INDEX loci_patient ON loci(patient_id);')
 tasks=pd.read_csv(c.MANIFEST/'tasks_3.tsv',sep='\t',keep_default_na=False)
 all_types={};type_rows=[];patient_rows=[];summaries=[];counts=[]
 for task in tasks.to_dict('records'):
  directory=c.RESULT/'configurations'/task['task_id'];reader=CompactReader(directory/'compact');support=directory/'support'
  assert c.read_json(support/'complete.json')['status']=='measured_exact_0p5um'
  areas=np.load(support/'footprint_area_px.npy',mmap_mode='r');components=np.load(support/'footprint_components.npy',mmap_mode='r');bboxes=np.load(support/'footprint_bbox_px.npy',mmap_mode='r')
  obs=Counter();loccounts=Counter();locwindow=Counter();view_order=Counter();browser=[]
  for file in sorted((directory/'compact/observations').glob('*.json')):
   r=c.read_json(file)
   for key,value in r['type_counts'].items():obs[int(key)]+=int(value)
  shard_for={lid:s['file'] for s in reader.summary['locus_shards'] for lid in range(s['first_locus_id'],s['stop_locus_id'])}
  for loc in reader.iter_loci():
   lid=int(loc['locus_id']);t=int(loc['type_numeric']);a=int(areas[lid]);cc=int(components[lid]);box=json.dumps(bboxes[lid].tolist())
   loccounts[t]+=1;locwindow[t]+=int(loc['window_count']);view_order[(loc['view'],loc['node_count'])]+=1
   row=(task['patient_id'],task['wsi_id'],lid,loc['locus_key'],t,json.dumps(loc['region_ids']),json.dumps(loc['relation_map']),int(loc['window_count']),a,cc,box,shard_for[lid])
   con.execute('INSERT INTO loci VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',row)
   browser.append([lid,loc['locus_key'],loc['type_key'],loc['view'],loc['node_count'],json.dumps(loc['region_ids']),loc['window_count'],a*.25,cc,box])
  assert obs==locwindow and sum(obs.values())==reader.summary['observations']
  for t,record in reader.types.items():
   if t in all_types:assert all_types[t]==record
   all_types[t]=record
  table=pd.read_parquet(support/'type_support_summary.parquet')
  for row in table.to_dict('records'):
   t=int(row['type_numeric']);type_rows.append({**row,'patient_id':task['patient_id'],'wsi_id':task['wsi_id'],'present':True,'observation_count':obs[t],'locus_count':loccounts[t],'catalogue_status':'complete','measurement_status':'geometry_and_host_interface_complete_real_Q_O_F_not_measured','primary_inference_eligibility':'not_measured_not_frozen'})
  summary={'patient_id':task['patient_id'],'wsi_id':task['wsi_id'],'task_id':task['task_id'],'windows':len(reader.windows),'observations':reader.summary['observations'],'loci':reader.summary['loci'],'types':len(reader.types),'D_area_px':int(task['support_pixels']),'multiwindow_loci':sum(r[6]>1 for r in browser),'max_locus_windows':max((r[6] for r in browser),default=0),'max_locus_area_um2':float(areas.max()*.25),'catalogue_status':'complete','measurement_status':'geometry_host_complete_real_Q_O_F_not_measured','primary_inference_eligibility':'not_measured_primary_context_not_frozen'}
  summaries.append(summary)
  for (v,n),count in sorted(view_order.items()):counts.append({'patient_id':task['patient_id'],'view':v,'node_count':n,'loci':count,'observations':sum(value for t,value in obs.items() if reader.types[t]['view']==v and reader.types[t]['node_count']==n),'types':sum(r['view']==v and r['node_count']==n for r in reader.types.values())})
  (out/(task['patient_id']+'.html')).write_text(_browser(task['patient_id']+' · 全部空间locus',['locus_id','locus_key','type_key','view','阶数','实际parent','见证窗','精确D面积µm²','四连通片段','精确bbox(0.5µm)'],browser,'<p><a href="index.html">目录入口</a> · <a href="../atlas/index.html">原36位置图册</a></p><p>支持为完整locus参与parent的真实D并集。locus不是独立生物事件；bbox仅定位，精确支持由双向atom索引查询。</p>'))
 for t,row in sorted(all_types.items()):con.execute('INSERT INTO types VALUES(?,?,?,?,?,?)',(t,row['type_key'],row['view'],row['node_count'],row['shape'],row['canonical_json']))
 types=pd.DataFrame(all_types.values()).sort_values('type_numeric');types.to_parquet(out/'types.parquet',index=False)
 measured=pd.DataFrame(type_rows);full=[]
 keys=['union_area_px','group_single_hit_area_px','within_type_single_locus_area_px','same_type_multi_locus_area_px','different_type_conflict_area_px','unknown_area_px','observation_count','locus_count']
 for task in tasks.to_dict('records'):
  bytype={int(x['type_numeric']):x for x in measured[measured.patient_id.eq(task['patient_id'])].to_dict('records')}
  for t,typ in sorted(all_types.items()):
   if t in bytype:full.append(bytype[t])
   else:full.append({'patient_id':task['patient_id'],'wsi_id':task['wsi_id'],'type_numeric':t,'type_key':typ['type_key'],'view':typ['view'],'node_count':typ['node_count'],'present':False,**{k:0 for k in keys},'catalogue_status':'complete_absent_in_processed_WSI','measurement_status':'geometry_absent_real_cells_not_measured','primary_inference_eligibility':'not_measured_not_frozen'})
 full=pd.DataFrame(full);full.to_parquet(out/'type_patient_support.parquet',index=False);full.to_sql('type_patient_support',con,index=False)
 con.commit();con.close();pending.replace(out/'catalogue.sqlite')
 coverage=[]
 for t,rows in full.groupby('type_numeric'):
  typ=all_types[int(t)];coverage.append({**typ,'present_patients_in_complete_three':int(rows.present.sum()),'processed_denominator':3,'source_denominator':356,'other_353_status':'not_processed','confirmed_source_count_lower_bound':int(rows.present.sum()),'all_356_motif_coverage':'not_measured','observations':int(rows.observation_count.sum()),'loci':int(rows.locus_count.sum()),'union_area_um2_sum_across_distinct_patients':float(rows.union_area_px.sum()*.25)})
 coverage=pd.DataFrame(coverage);coverage.to_parquet(out/'type_coverage_three_only.parquet',index=False)
 source=pd.read_csv(c.ROOT/'manifests/v16_2f_full_development_G20_v1/development_patient_order_356.tsv',sep='\t')
 source=source[['development_order','patient_id','wsi_id']].copy();source['catalogue_status']=np.where(source.patient_id.isin(tasks.patient_id),'complete','not_processed');source['motif_presence']=np.where(source.patient_id.isin(tasks.patient_id),'see_complete_type_patient_table','NA_not_processed');source['measurement_status']='real_Q_O_F_not_measured';source['primary_inference_eligibility']='not_measured_not_frozen';source.to_csv(out/'source_356_status.tsv',sep='\t',index=False)
 pd.DataFrame(summaries).to_csv(out/'patient_summary.tsv',sep='\t',index=False);pd.DataFrame(counts).to_csv(out/'view_order_counts.tsv',sep='\t',index=False)
 links='<p><a href="../atlas/index.html">原36位置完整locus图册</a> · <a href="catalogue.sqlite">完整可查询SQLite</a> · <a href="source_356_status.tsv">356来源缺失账</a></p><p>'+ ' · '.join('<a href="'+x['patient_id']+'.html">'+x['patient_id']+'全部locus</a>' for x in summaries)+'</p><p>仅三张完整baseline。出现人数n/3只描述本面板；其余353未处理，不是absent。类型按具体S、view、阶数、完整关系和角色区分，不按覆盖/Q/OS筛除。支持面积在每type内按atom并集，各type间不可相加当独立机会。</p>'
 data=[]
 for r in coverage.to_dict('records'):
  canon=json.loads(r['canonical_json']);data.append([r['type_numeric'],r['type_key'],r['view'],r['node_count'],r['shape'],json.dumps(canon['states']),json.dumps(canon['edge_codes']),str(r['present_patients_in_complete_three'])+'/3',r['observations'],r['loci'],r['union_area_um2_sum_across_distinct_patients']])
 (out/'index.html').write_text(_browser('V16-3O 完整具体组织motif目录',['数值编码','type_key','view','阶数','结构','具体S(0-based)','规范边码','三人实际出现','观察数','locus数','各患者type并集面积µm²之和'],data,links))
 result={'status':'complete','patients':summaries,'total_unique_types':len(all_types),'total_observations':sum(x['observations'] for x in summaries),'total_loci':sum(x['loci'] for x in summaries),'source_patients':356,'processed_patients':3,'not_processed_patients':353,'real_Q_O_F':'not_measured','primary_context':'not_frozen','formal_adoption':False}
 c.write_json(out/'complete.json',result);print(json.dumps(result,indent=2));return result

def search_catalogue(patient_id=None,type_key=None,locus_key=None,limit=100,offset=0):
 """Read-only stable-key search; use limit/offset for exhaustive pagination."""
 conditions=[];values=[]
 for col,value in [('l.patient_id',patient_id),('t.type_key',type_key),('l.locus_key',locus_key)]:
  if value is not None:conditions.append(col+'=?');values.append(value)
 if not isinstance(limit,int) or limit<1 or not isinstance(offset,int) or offset<0:raise ValueError('positive limit and nonnegative offset required')
 sql='SELECT l.*,t.type_key,t.view,t.node_count,t.shape,t.canonical_json FROM loci l JOIN types t USING(type_numeric)'+(' WHERE '+' AND '.join(conditions) if conditions else '')+' ORDER BY l.patient_id,l.locus_id LIMIT ? OFFSET ?'
 with sqlite3.connect('file:'+str(c.RESULT/'catalogue/catalogue.sqlite')+'?mode=ro',uri=True) as con:
  con.row_factory=sqlite3.Row;return [dict(x) for x in con.execute(sql,values+[limit,offset])]
