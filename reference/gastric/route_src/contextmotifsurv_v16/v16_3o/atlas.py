"""Fixed L36 atlas with exact local D and complete O locus support overviews."""
from collections import defaultdict
import html,json,math,os,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from . import common as c
from .api import open_query
from .compact import VIEWS

COLORS=np.array([tuple(bytes.fromhex(x)) for x in ('1f77b4','aec7e8','ff7f0e','ffbb78','2ca02c','98df8a','d62728','ff9896','9467bd','c5b0d5','8c564b','c49c94','e377c2','f7b6d2','7f7f7f','c7c7c7','bcbd22','dbdb8d','17becf','9edae5')],np.uint8)
STATUS_COLORS=np.array([[225,225,225],[36,155,91],[216,68,57],[169,68,180]],np.uint8)
STYLE='body{font:16px system-ui;max-width:1400px;margin:24px auto;padding:0 15px;color:#17212b} img{max-width:100%;image-rendering:pixelated} .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px} .card{border:1px solid #ccc;padding:12px} table{border-collapse:collapse;font-size:13px} td,th{padding:6px;border:1px solid #ccc;overflow-wrap:anywhere} code{overflow-wrap:anywhere} input{padding:8px;width:60%} .muted{color:#53606d}'

def page(title,body):return '<!doctype html><html lang="zh"><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style><body><h1>'+html.escape(title)+'</h1>'+body+'</body></html>'
def rel(target,start):return os.path.relpath(target,start)
def save(path,array):Image.fromarray(array).save(path)
def family(t):return (VIEWS[int(t)//1_000_000],3 if int(t)%1_000_000>=300_000 else 2)

def make_atlas():
 c.check_lock();out=c.RESULT/'atlas';out.mkdir(exist_ok=True)
 fixed=pd.read_csv(c.MANIFEST/'regression_windows_36.tsv',sep='\t').sort_values(['patient_id','i','j'])
 tasks=pd.read_csv(c.MANIFEST/'tasks_3.tsv',sep='\t',keep_default_na=False)
 receipts=[];representatives=[];patient_overviews=[]
 for task in tasks.to_dict('records'):
  q=open_query(task['wsi_id']);f=q.factorization
  directory=out/task['patient_id'];directory.mkdir(exist_ok=True)
  # One display-only global raster; bins count exact D pixels, no filled boxes.
  ox,oy=q.support.origin_px;h,w=q.support.shape;scale=max(1,math.ceil(max(h,w)/1200))
  H,W=math.ceil(h/scale),math.ceil(w/scale)
  total=np.zeros(H*W,np.int64);weighted=np.zeros((H*W,3),np.int64);atom_bins={}
  cells=defaultdict(list)
  for a in f.atoms:cells[(a['cell_i'],a['cell_j'])].append(a)
  for (i,j),atoms in sorted(cells.items()):
   x0,y0=q.base_x+i*448,q.base_y+j*448
   lab=q.support.read_global(y0,y0+448,x0,x0+448)
   for a in atoms:
    ys,xs=np.where(lab==a['region_id'])
    bi=((ys+y0-oy)//scale)*W+(xs+x0-ox)//scale
    ids,counts=np.unique(bi,return_counts=True)
    assert int(counts.sum())==int(a['area_px']) and np.all((ids>=0)&(ids<len(total)))
    atom_bins[int(a['atom_id'])]=(ids,counts)
    total[ids]+=counts
    weighted[ids]+=counts[:,None]*COLORS[q.support.states[int(a['region_id'])]]
  assert int(total.sum())==int(task['support_pixels'])
  rgb=np.full((H*W,3),250,np.uint8);ok=total>0
  rgb[ok]=(weighted[ok]/total[ok,None]).astype(np.uint8)
  overview=rgb.reshape(H,W,3);save(directory/'whole_D_states.png',overview)
  patient_overviews.append({'patient_id':task['patient_id'],'image':str(directory/'whole_D_states.png'),'display_bin_pixels':scale,'D_pixels':int(total.sum())})
  manifest=q.reader.contract['task'];loci_images={}
  for win in fixed[fixed.patient_id.eq(task['patient_id'])].to_dict('records'):
   wd=out/win['window_id'];wd.mkdir(exist_ok=True)
   box=[int(win[k+'_px']) for k in ('x0','y0','x1','y1')];x0,y0,x1,y1=box
   labels=q.support.read_global(y0,y1,x0,x1);positive=labels>=0
   D=np.full((*labels.shape,3),250,np.uint8)
   for rid in np.unique(labels[positive]):D[labels==rid]=COLORS[q.support.states[int(rid)]]
   save(wd/'exact_D_states.png',D)
   # Every point within one parent x anchor cell shares the same exact membership.
   membership={};groups={g:np.full((*labels.shape,3),250,np.uint8) for g in [(v,n) for v in VIEWS for n in (2,3)]}
   for jj in (int(win['j']),int(win['j'])+1):
    for ii in (int(win['i']),int(win['i'])+1):
     sx=q.base_x+ii*448-x0;sy=q.base_y+jj*448-y0
     chunk=labels[sy:sy+448,sx:sx+448]
     for rid in np.unique(chunk[chunk>=0]):
      aid=f.atom_lookup[(int(rid),ii,jj)];ids=list(map(int,q.get_atom_loci(aid)))
      membership[aid]=ids
      selected=defaultdict(list)
      for lid in ids:selected[family(q.locus_type_numeric[lid])].append(lid)
      for g,arr in groups.items():
       n=len(selected[g]);arr[sy:sy+448,sx:sx+448][chunk==rid]=STATUS_COLORS[min(n,2)]
   old=c.ROOT/'results/v16_3l_semantic_region_local_motif_v1/atlas'/win['window_id']/'index.html'
   body='<p><a href="../index.html">O图册入口</a> · <a href="'+rel(old,wd)+'">原L同位置图册</a></p>'
   body+='<p>G original baseline；原生0.5µm D方格。背景RGB：NA（未重读WSI）。具体S颜色按0–19固定；D外近白。完整locus可能延伸至本窗之外；以下代表只按locus_key排序首项选取，未按面积或覆盖选例。</p>'
   body+='<div class="card"><h2>完整真实D及具体S</h2><img width="600" src="exact_D_states.png"></div><h2>六组工程选择的真实D命中</h2><p>灰=none，绿=single，红=multi，紫=unknown；D外近白。组间不可相加，不据此挑主context。</p><div class="grid">'
   all_lids=sorted(set(l for ids in membership.values() for l in ids));candidates=defaultdict(list)
   for lid in all_lids:candidates[family(q.locus_type_numeric[lid])].append(q.get_locus(lid))
   for (view,n),arr in groups.items():
    filename=f'{view}_{n}_conflict.png';save(wd/filename,arr)
    body+='<div class="card"><h3>'+view+' / '+str(n)+'</h3><img src="'+filename+'">'
    choices=sorted(candidates[(view,n)],key=lambda a:a['locus_key'])
    if choices:
     loc=choices[0];lid=int(loc['locus_id']);atoms=q.get_locus_atom_ids(lid)
     if lid not in loci_images:
      pix=np.zeros(len(total),np.int64)
      for aid in atoms:
       ids,counts=atom_bins[int(aid)];pix[ids]+=counts
      assert int(pix.sum())==int(q.footprint_area_px[lid])
      im=np.full((len(total),3),250,np.uint8);im[ok]=[222,225,228]
      active=pix>0;ratio=np.zeros(len(total));ratio[ok]=pix[ok]/total[ok]
      # Exact nonzero support bins, display color density encodes occupied-D fraction.
      im[active]=np.column_stack([255-180*ratio[active],230-120*ratio[active],170-120*ratio[active]]).astype(np.uint8)
      path=directory/f'locus_{lid}.png';save(path,im.reshape(H,W,3));loci_images[lid]=path
     local=np.full((*labels.shape,3),250,np.uint8);local[positive]=[223,226,229]
     for aid,ids in membership.items():
      if lid not in ids:continue
      a=f.atoms[aid];ii,jj=int(a['cell_i']),int(a['cell_j']);sx=q.base_x+ii*448-x0;sy=q.base_y+jj*448-y0
      region=labels[sy:sy+448,sx:sx+448];local[sy:sy+448,sx:sx+448][region==a['region_id']]=[217,115,38]
     localname=f'{view}_{n}_representative.png';save(wd/localname,local)
     text={'window_id':win['window_id'],'patient_id':task['patient_id'],'view':view,'node_count':n,'locus_id':lid,'locus_key':loc['locus_key'],'type_key':loc['type_key'],'window_count':int(loc['window_count']),'footprint_area_px':int(q.footprint_area_px[lid]),'footprint_components':int(q.footprint_components[lid]),'selected_by':'minimum locus_key among all full-locus memberships intersecting this fixed window','overview':str(loci_images[lid])}
     representatives.append(text)
     body+='<p>首例locus '+str(lid)+'；'+str(loc['window_count'])+'个见证窗；真实D面积 '+str(.25*text['footprint_area_px'])+' µm²；'+str(text['footprint_components'])+'个四连通支持片段。</p><p><code>'+html.escape(loc['type_key'])+'</code></p><p>本窗精确支持</p><img src="'+localname+'"><p>全片位置与该locus完整支持（显示bin='+str(scale*.5)+'µm；精确查询仍0.5µm）</p><a href="'+rel(loci_images[lid],wd)+'"><img src="'+rel(loci_images[lid],wd)+'"></a>'
    else:
     representatives.append({'window_id':win['window_id'],'patient_id':task['patient_id'],'view':view,'node_count':n,'locus_id':None,'status':'no_member_locus_in_fixed_window'})
     body+='<p>固定位置无本组locus，保留空槽。</p>'
    body+='</div>'
   body+='</div>'
   (wd/'index.html').write_text(page(win['window_id']+' · O完整locus',body))
   receipts.append({'window_id':win['window_id'],'positive_D_pixels':int(positive.sum()),'loci_intersecting_window':len(all_lids),'membership_atoms':len(membership),'baseline_RGB':'NA','status':'complete'})
  print(json.dumps({'atlas_patient':task['patient_id'],'windows':12,'full_locus_images':len(loci_images)}),flush=True)
 pd.DataFrame(receipts).to_csv(out/'windows_36.tsv',sep='\t',index=False)
 pd.DataFrame(representatives).to_parquet(out/'representative_slots_216.parquet',index=False)
 body='<p>仅3张固定G baseline。原36位置全部保留；目录中的locus支持覆盖整张WSI。baseline RGB保持NA。图像为技术展示，不作为病理真值或独立事件证明。</p><p><a href="../catalogue/index.html">完整type/患者/locus检索入口</a></p><div class="grid">'
 for task in tasks.to_dict('records'):
  body+='<div class="card"><h2>'+task['patient_id']+'</h2><img src="'+task['patient_id']+'/whole_D_states.png">'
  for w in fixed[fixed.patient_id.eq(task['patient_id'])].itertuples():body+='<p><a href="'+w.window_id+'/index.html">'+w.window_id+'</a></p>'
  body+='</div>'
 body+='</div>'; (out/'index.html').write_text(page('V16-3O 固定baseline完整locus图册',body))
 c.write_json(out/'complete.json',{'status':'complete','positions':len(receipts),'representative_slots':len(representatives),'present_slots':sum(x.get('locus_id') is not None for x in representatives),'patient_overviews':patient_overviews,'RGB':'baseline_NA','exact_support_atlas':True,'global_thumbnail_is_display_only':True})
 return c.read_json(out/'complete.json')
