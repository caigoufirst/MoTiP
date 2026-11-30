"""P-only frozen BR tiling, CellViT assets and complete cross-tile deduplication."""
from pathlib import Path
from collections import Counter, defaultdict
import os, sys, json, math, time, hashlib, gc, fcntl, subprocess
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from functools import lru_cache
from .runtime import ROOT, RESULT, MANIFEST, PROVENANCE, LOG, now, write_json
from .graph_opportunities import OAtomOracle, file_sha256, atomic_table

WSI='TCGA-BR-7703-01Z-00-DX1'
NS='v16_3p_br_uncolored_opportunity_v1'
MODEL=ROOT.parents[1]/'datasets/contextmotifsurv_v1_3/models/cellvitpp_sam_h'
CHECKPOINT=MODEL/'CellViT-SAM-H-x40-AMP.pth'
SOURCE=MODEL/'CellViT-plus-plus-source'
MODEL_HASH='356418f19d9d478f164c7a31f85274584fefaa02355815c09f52346c658c8ec4'
PARENT={1:'tumor',2:'inflammatory',3:'stromal',5:'non_tumor_epithelial'}

@lru_cache(maxsize=1)
def br_oracle():
    return OAtomOracle.from_br()

def affine_points(points, tile, centers=True):
    a=np.asarray(points,np.float64)
    scale=np.array([tile['scale_x_um'],tile['scale_y_um']])
    offset=np.array([tile['content_offset_x'],tile['content_offset_y']])
    origin=np.array([tile['read_x0_level0']*tile['mpp_x'],tile['read_y0_level0']*tile['mpp_y']])
    return origin+(a-offset+(0.5 if centers else 0))*scale

def make_tile(row, col, width, height, mx, my):
    x,y=col*960,row*960
    vw=min(1024,math.ceil(width*mx/.25)-x); vh=min(1024,math.ceil(height*my/.25)-y)
    rx,ry=round(x*.25/mx),round(y*.25/my)
    rw=min(max(1,round(vw*.25/mx)),width-rx)
    rh=min(max(1,round(vh*.25/my)),height-ry)
    if min(vw,vh,rw,rh)<=0: raise ValueError('nonpositive canonical readbox')
    return dict(tile_id=f'r{row:05d}_c{col:05d}',row_index=row,column_index=col,
        x0_target_px=x,y0_target_px=y,nominal_x_um=x*.25,nominal_y_um=y*.25,
        valid_width_target_px=vw,valid_height_target_px=vh,resize_width=vw,resize_height=vh,
        read_x0_level0=rx,read_y0_level0=ry,actual_read_width=rw,actual_read_height=rh,
        mpp_x=mx,mpp_y=my,scale_x_um=mx*rw/vw,scale_y_um=my*rh/vh,
        content_offset_x=0,content_offset_y=0,pad_left=0,pad_top=0,pad_right=1024-vw,pad_bottom=1024-vh,
        actual_x0_um=rx*mx,actual_y0_um=ry*my,actual_x1_um=(rx+rw)*mx,actual_y1_um=(ry+rh)*my,
        origin_delta_x_um=rx*mx-x*.25,origin_delta_y_um=ry*my-y*.25,
        nominal_mpp=.25,tile_size=1024,stride=960,overlap=64,read_level=0)

def setup():
    """Read only BR header; enumerate actual read rectangles, bind inputs once."""
    if (MANIFEST/'tiling.json').exists() and (PROVENANCE/'model_identity.json').exists():
        print('P setup already complete; frozen tiling/device assignment preserved',flush=True)
        return
    import yaml, openslide, importlib.metadata as metadata
    o=br_oracle()
    acq=json.loads((Path(o.task['acquisition_dir'])/'acquisition_summary.json').read_text())
    old=acq['header']['path']; mapping=yaml.safe_load((ROOT/'configs/runtime/paths.migrated.yaml').read_text())
    paths=sorted(mapping['prefix_mappings'],key=lambda x:len(x['old']),reverse=True)
    path=None
    for m in paths:
        if old==m['old'] or old.startswith(m['old']+'/'):
            path=Path(m['new']+old[len(m['old']):]);break
    assert path and path.name==WSI+'.405deaeb-de87-480f-b676-3657d92d1f68.svs'
    with openslide.OpenSlide(str(path)) as s:
        props=dict(s.properties); width,height=s.dimensions
        mx,my=float(props[openslide.PROPERTY_NAME_MPP_X]),float(props[openslide.PROPERTY_NAME_MPP_Y])
        header=dict(path=str(path),dimensions_level0=[width,height],mpp_x=mx,mpp_y=my,
            level_dimensions=s.level_dimensions,level_downsamples=s.level_downsamples,properties=props,
            filename=path.name,size_bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
    assert [width,height]==acq['header']['dimensions_level0'] and mx==acq['header']['mpp_x'] and my==acq['header']['mpp_y']
    write_json(MANIFEST/'wsi_header.json',header)
    all_tiles=[]
    for rr in range(math.ceil(math.ceil(height*my/.25)/960)):
        for cc in range(math.ceil(math.ceil(width*mx/.25)/960)):
            t=make_tile(rr,cc,width,height,mx,my)
            # Test actual rectangle against complete D pixel squares, never tissue fraction or center.
            x0=max(0,math.floor(t['actual_x0_um']*2));x1=min(o.shape[1],math.ceil(t['actual_x1_um']*2))
            y0=max(0,math.floor(t['actual_y0_um']*2));y1=min(o.shape[0],math.ceil(t['actual_y1_um']*2))
            if x1>x0 and y1>y0:
                sub=np.unpackbits(o.packed[y0:y1,x0//8:(x1+7)//8],axis=1,bitorder='little')[:,x0%8:x0%8+x1-x0]
                count=int(sub.sum())
            else: count=0
            t['actual_intersection_D_pixels']=count;t['selected']=bool(count)
            all_tiles.append(t)
    frame=pd.DataFrame(all_tiles); chosen=frame[frame.selected].copy().reset_index(drop=True)
    chosen['tile_ordinal']=np.arange(len(chosen))
    atomic_table(MANIFEST/'tile_grid_all.parquet',pa.Table.from_pandas(frame,preserve_index=False))
    atomic_table(MANIFEST/'tiles.parquet',pa.Table.from_pandas(chosen,preserve_index=False))
    write_json(MANIFEST/'tiling.json',{'UTC':now(),'grid_tiles':len(frame),'selected_tiles':len(chosen),
        'tile_selection':'every actual integer readbox with positive D-square intersection; no fraction gate',
        'rounding':'per axis Python round ties to even; target extent ceil; source width clipped at WSI edge',
        'coordinate':'native upper-left pixel-square origin; centroid/contour index +0.5; bbox boundaries +0',
        'padding':'resize valid readbox to valid target dimensions then paste at offset0 in white1024 canvas',
        'D_pixels':150743585,'O_input_identity':o.source_identity,'tiles_sha256':file_sha256(MANIFEST/'tiles.parquet')})
    # One full checkpoint identity hash, no repeated historical tree hashing.
    record=PROVENANCE/'model_identity.json'
    if not record.exists():
        h=file_sha256(CHECKPOINT);assert h==MODEL_HASH,h
        rev=subprocess.run(['git','-C',str(SOURCE),'rev-parse','HEAD'],capture_output=True,text=True)
        assert rev.returncode==0 and rev.stdout.strip()=='463c5c44bfdebfbe3943597eaa84daf3f5e26a5f'
        files=[SOURCE/'cellvit/models/cell_segmentation/cellvit_sam.py',SOURCE/'cellvit/models/cell_segmentation/postprocessing.py',
               ROOT.parent/'contextmotifsurv_v1_3/scripts/h0b_cell_wsi_engineering.py',ROOT.parent/'contextmotifsurv_v1_3/src/contextmotifsurv/cells/engineering.py']
        versions={}
        for name in ['torch','torchvision','numpy','scipy','shapely','pyarrow','pandas','Pillow','timm','numba','scikit-image','openslide-python']:
            versions[name]=metadata.version(name)
        write_json(record,{'UTC':now(),'checkpoint':str(CHECKPOINT),'sha256':h,'source_revision':rev.stdout.strip(),
            'source_root':str(SOURCE),'key_code_sha256':{str(p):file_sha256(p) for p in files},'dependencies':versions,
            'python':sys.version,'P_environment':str(ROOT.parents[1]/'envs/contextmotifsurv-v16-3p-v1'),
            'legacy_environment_changed':False,'source_code_changed':False})
    print(json.dumps({'setup':'complete','tiles':len(chosen),'header':header['dimensions_level0']}),flush=True)

def read_tile(slide,t):
    from PIL import Image
    region=slide.read_region((int(t['read_x0_level0']),int(t['read_y0_level0'])),0,
                            (int(t['actual_read_width']),int(t['actual_read_height']))).convert('RGB')
    resized=region.resize((int(t['resize_width']),int(t['resize_height'])),Image.Resampling.BILINEAR)
    canvas=Image.new('RGB',(1024,1024),(255,255,255));canvas.paste(resized,(0,0))
    return np.asarray(canvas)

def extract_assets(t,rgb,predictions,instance_map,cells,patch_size):
    """Retain exact instance map, ragged binary masks/crops and frozen bbox tokens."""
    from shapely.geometry import Polygon
    import torch
    o=br_oracle()
    token_map=predictions['tokens'][0]
    inst=instance_map[0].cpu().numpy().astype(np.int32)
    rows=[];tokens=[];mask_bits=[];rgb_flat=[];mask_offset=rgb_offset=0
    for local_id,cell in sorted(cells.items()):
        bbox=np.asarray(cell['bbox'],np.int64); y0,x0,y1,x1=map(int,bbox.ravel())
        mask=(inst[y0:y1,x0:x1]==int(local_id));assert mask.any()
        packed=np.packbits(mask.ravel(),bitorder='little');crop=np.ascontiguousarray(rgb[y0:y1,x0:x1])
        tr0=max(0,math.floor(y0/patch_size));tc0=max(0,math.floor(x0/patch_size))
        tr1=min(token_map.shape[1],math.ceil(y1/patch_size));tc1=min(token_map.shape[2],math.ceil(x1/patch_size))
        assert tr1>tr0 and tc1>tc0
        vector=token_map[:,tr0:tr1,tc0:tc1].mean(dim=(1,2)).float().cpu().numpy()
        assert vector.dtype==np.float32 and np.isfinite(vector).all()
        centroid=np.asarray(cell['centroid'],np.float64); contour=np.asarray(cell['contour'],np.float64)
        xy=affine_points(centroid,t); global_contour=affine_points(contour,t)
        poly=Polygon(global_contour);repair=not poly.is_valid
        if repair: poly=poly.buffer(0)
        if poly.is_empty or not math.isfinite(poly.area) or poly.area<=0: raise RuntimeError('unrecoverable contour')
        raw_id=f'{WSI}:{t["tile_id"]}:n{int(local_id):06d}'
        atom,status=o.query_points(xy[0],xy[1]);assert int(status)!=2
        boxxy=affine_points(np.array([[x0,y0],[x1,y1]]),t,centers=False)
        tile_trunc=bool(mask[0,:].any() and y0==0 or mask[-1,:].any() and y1==1024 or mask[:,0].any() and x0==0 or mask[:,-1].any() and x1==1024)
        wsi_edge=bool(x1>=t['resize_width'] and t['pad_right']>0 or y1>=t['resize_height'] and t['pad_bottom']>0)
        rows.append(dict(raw_id=raw_id,tile_id=t['tile_id'],tile_ordinal=int(t['tile_ordinal']),local_instance_id=int(local_id),
            x_um=float(xy[0]),y_um=float(xy[1]),centroid_local=centroid.tolist(),bbox_local=bbox.ravel().tolist(),
            contour_local_json=json.dumps(contour.tolist(),separators=(',',':')),contour_global_json=json.dumps(global_contour.tolist(),separators=(',',':')),
            bbox_global_um=boxxy.ravel().tolist(),contour_wkb=poly.wkb,contour_area_um2=float(poly.area),contour_repaired=repair,
            raw_type=int(cell['type']),type_prob=float(cell['type_prob']),type_prob_semantics='instance_type_pixel_vote_count_divided_by_mask_count_plus_1e-6',
            in_D=int(status)==0,atom_id=int(atom),tile_truncated=tile_trunc,wsi_edge=wsi_edge,
            intersects_padding=bool(x1>t['resize_width'] or y1>t['resize_height']),
            token_row=len(tokens),token_grid_bbox=[tr0,tc0,tr1,tc1],mask_offset=mask_offset,mask_bytes=len(packed),
            crop_offset=rgb_offset,crop_bytes=crop.size,mask_height=y1-y0,mask_width=x1-x0,
            raw_mask_pixels=int(mask.sum()),affine_version='actual_readbox_pixel_center_v1',morphology_texture_status='not_computed'))
        tokens.append(vector);mask_bits.append(packed);rgb_flat.append(crop.ravel())
        mask_offset+=len(packed);rgb_offset+=crop.size
    arrays=dict(instance_map=inst,rgb=rgb,padding_mask=np.indices((1024,1024))[1]>=int(t['resize_width']),
        tokens=np.asarray(tokens,np.float32).reshape(len(tokens),token_map.shape[0]),
        masks=np.concatenate(mask_bits) if mask_bits else np.empty(0,np.uint8),
        crops=np.concatenate(rgb_flat) if rgb_flat else np.empty(0,np.uint8),
        token_map=token_map.detach().cpu().numpy())
    arrays['padding_mask'] |= np.indices((1024,1024))[0]>=int(t['resize_height'])
    return rows,arrays

def process_tile(slide,model,post,t):
    import torch,torch.nn.functional as F
    rgb=read_tile(slide,t); norm=((rgb.astype(np.float32)/255-.5)/.5).transpose(2,0,1)
    tensor=torch.from_numpy(np.ascontiguousarray(norm)).unsqueeze(0).to('cuda')
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
        pred=model(tensor,retrieve_tokens=True)
    if os.environ.get('V16_3P_CUDA_DIAGNOSTIC')=='1':
        print(json.dumps({'token_shape':list(pred['tokens'].shape),'token_stride':list(pred['tokens'].stride()),
              'token_dtype':str(pred['tokens'].dtype),'token_storage_offset':pred['tokens'].storage_offset()}),flush=True)
    pred['nuclei_binary_map']=F.softmax(pred['nuclei_binary_map'],dim=1).permute(0,2,3,1).float()
    pred['nuclei_type_map']=F.softmax(pred['nuclei_type_map'],dim=1).permute(0,2,3,1).float()
    pred['hv_map']=pred['hv_map'].permute(0,2,3,1).float()
    instance_map,batch_cells=post.post_process_batch(pred)
    if os.environ.get('V16_3P_CUDA_DIAGNOSTIC')=='1':
        out=RESULT/'raw_tiles'/t['tile_id'];out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'pre_token_CPU_assets.npz',rgb=rgb,instance_map=instance_map[0].cpu().numpy())
        write_json(out/'pre_token_native_cells.json',{'tile':t,'raw_cells':{int(k):v for k,v in batch_cells[0].items()},'UTC':now(),
            'token_shape':list(pred['tokens'].shape),'token_stride':list(pred['tokens'].stride())})
        np.savez_compressed(out/'pre_token_native_assets.npz',rgb=rgb,instance_map=instance_map[0].cpu().numpy(),
                            token_map=pred['tokens'][0].detach().cpu().numpy())
        write_json(out/'pre_token_native_cells.json',{'tile':t,'raw_cells':{int(k):v for k,v in batch_cells[0].items()},'UTC':now(),
            'token_shape':list(pred['tokens'].shape),'token_stride':list(pred['tokens'].stride())})
    try:
        rows,arrays=extract_assets(t,rgb,pred,instance_map,batch_cells[0],int(model.patch_size))
    except BaseException as exc:
        out=RESULT/'raw_tiles'/t['tile_id'];out.mkdir(parents=True,exist_ok=True)
        write_json(out/'failed_cells.json',{'tile':t,'raw_cells':{int(k):v for k,v in batch_cells[0].items()},'error':repr(exc),'UTC':now()})
        try:
            np.savez_compressed(out/'failed_native_assets.npz',rgb=rgb,instance_map=instance_map[0].cpu().numpy(),
                                token_map=pred['tokens'][0].detach().cpu().numpy())
        except BaseException as asset_error:
            write_json(out/'failed_native_snapshot.json',{'original_error':repr(exc),'snapshot_error':repr(asset_error),'UTC':now()})
        raise
    return rows,arrays

def save_tile(t,rows,arrays,uuid,config_hash,runtime_id):
    out=RESULT/'raw_tiles'/t['tile_id'];out.mkdir(parents=True,exist_ok=True)
    tmp=out/'assets.npz.tmp'
    with tmp.open('wb') as f: np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    tmp.replace(out/'assets.npz')
    # Explicit schema handles empty model tiles without inventing detections.
    if rows: table=pa.Table.from_pylist(rows)
    else: table=pa.table({'raw_id':pa.array([],pa.string()),'tile_id':pa.array([],pa.string()),'in_D':pa.array([],pa.bool_())})
    atomic_table(out/'nuclei.parquet',table)
    write_json(out/'tile.json',t)
    write_json(out/'complete.json',{'UTC':now(),'status':'complete','tile_id':t['tile_id'],'ordinal':int(t['tile_ordinal']),
        'rows':len(rows),'D_raw':sum(r['in_D'] for r in rows),'GPU_UUID':uuid,'batch':1,'config_sha256':config_hash,'runtime_id':runtime_id,
        'files':{p.name:file_sha256(p) for p in [out/'assets.npz',out/'nuclei.parquet',out/'tile.json']}})

def gpu_worker(slot=0, first_pair=False):
    import torch,openslide
    from ..execution_resources import python_identity,validate_gpu_process_names,parse_gpu_xml,choose_idle_gpus
    cfg=json.loads((MANIFEST/'inference_config.json').read_text());uuid=cfg['GPU_UUIDs'][slot]
    selection=json.loads((MANIFEST/'selections/complete.json').read_text())
    assert file_sha256(MANIFEST/'selections/selection_manifests.jsonl')==cfg['selection_manifests_sha256']
    assert file_sha256(MANIFEST/'tiles.parquet')==cfg['tiles_sha256']
    config_hash=file_sha256(MANIFEST/'inference_config.json')
    from .runtime_identity import require_runtime
    runtime_id=require_runtime()
    assert not first_pair or slot==0,'canonical first pair must retain slot0 UUID'
    if not first_pair:
        gate=json.loads((RESULT/'verification/first_pair_pass.json').read_text())
        assert gate.get('passed') is True and gate.get('status')=='complete'
        assert gate.get('runtime_id')==runtime_id
        assert gate.get('inference_config_sha256')==config_hash
        assert gate.get('first_pair_ids')==cfg['first_pair_ids']
        for item in gate['tile_receipt_bindings']:
            assert file_sha256(RESULT/'raw_tiles'/item['tile_id']/'complete.json')==item['complete_sha256']
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid and python_identity()['argv0']=='python'
    lockdir=ROOT.parents[1]/'resource_reservations';lockdir.mkdir(exist_ok=True)
    lock=(lockdir/(uuid+'.lock')).open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
    from xml.etree import ElementTree as ET
    doc=ET.fromstring(xml)
    for gpu in doc.findall('gpu'):
        if gpu.findtext('uuid')==uuid and cfg.get('allow_resident_Xorg'):
            for pr in list(gpu.findall('processes/process_info')):
                if pr.findtext('type')=='G' and pr.findtext('process_name')=='/usr/lib/xorg/Xorg': gpu.find('processes').remove(pr)
    obs=parse_gpu_xml(ET.tostring(doc,encoding='unicode'))
    assert uuid in choose_idle_gpus([o for o in obs if o.uuid==uuid],maximum=1),'GPU is occupied'
    write_json(PROVENANCE/f'gpu_reservation_slot{slot}_{time.time_ns()}.json',{'UTC':now(),'uuid':uuid,'pid':os.getpid(),'exclusive_local_flock':True,'foreign_Xorg_exception':cfg.get('allow_resident_Xorg',False),'raw_xml':xml})
    sys.path.insert(0,str(SOURCE))
    from cellvit.models.cell_segmentation.cellvit_sam import CellViTSAM
    from cellvit.models.cell_segmentation.postprocessing import DetectionCellPostProcessor
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import cv2;cv2.setNumThreads(1)
    cp=torch.load(CHECKPOINT,map_location='cpu',weights_only=False);c=cp['config']
    assert c['transformations.normalize.mean']==[.5,.5,.5] and c['transformations.normalize.std']==[.5,.5,.5]
    from contextmotifsurv.cells.engineering import derive_frozen_parent_mapping
    mapping=derive_frozen_parent_mapping(c)
    assert mapping.raw_name_by_id=={0:'Background',1:'Neoplastic',2:'Inflammatory',3:'Connective',4:'Dead',5:'Epithelial'}
    model=CellViTSAM(model_path=None,num_nuclei_classes=int(c['data.num_nuclei_classes']),num_tissue_classes=int(c['data.num_tissue_classes']),vit_structure=c['model.backbone'])
    msg=model.load_state_dict(cp['model_state_dict'],strict=True);assert not msg.missing_keys and not msg.unexpected_keys
    assert model.patch_size==16
    # CPU construction may take time; recheck immediately before first CUDA use.
    last_xml=subprocess.check_output(['nvidia-smi','-q','-x'],text=True)
    last_doc=ET.fromstring(last_xml)
    for gpu in last_doc.findall('gpu'):
        if gpu.findtext('uuid')==uuid and cfg.get('allow_resident_Xorg'):
            for pr in list(gpu.findall('processes/process_info')):
                if pr.findtext('type')=='G' and pr.findtext('process_name')=='/usr/lib/xorg/Xorg':gpu.find('processes').remove(pr)
    last_obs=parse_gpu_xml(ET.tostring(last_doc,encoding='unicode'))
    assert uuid in choose_idle_gpus([o for o in last_obs if o.uuid==uuid],maximum=1),'GPU became occupied before CUDA initialization'
    write_json(PROVENANCE/f'gpu_pre_cuda_slot{slot}_{time.time_ns()}.json',{'UTC':now(),'uuid':uuid,'raw_xml':last_xml})
    model.eval().to('cuda');del cp;gc.collect()
    names={}
    for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True).splitlines():
        pid,name=line.split(',',1);names[int(pid.strip())]=name.strip()
    validate_gpu_process_names({os.getpid()},names)
    write_json(PROVENANCE/f'model_load_slot{slot}_{time.time_ns()}.json',{'UTC':now(),'strict_load':True,'missing_keys':[],'unexpected_keys':[],
        'eval':not model.training,'patch_size':int(model.patch_size),'GPU_UUID':uuid,'torch':torch.__version__,'cuda':torch.version.cuda,
        'device':torch.cuda.get_device_name(),'GPU_process_name':names[os.getpid()],'pid':os.getpid(),'normalization':[.5,.5,.5],
        'raw_mapping':mapping.raw_name_by_id,'P_parent_mapping':PARENT,'old_aliases':mapping.parent_by_raw_id})
    from .cpu_postprocess import IsolatedPostprocessor
    post=IsolatedPostprocessor(slot)
    try:
        tiles=pd.read_parquet(MANIFEST/'tiles.parquet');selected=tiles[tiles.gpu_slot.eq(slot)]
        if first_pair:selected=tiles[tiles.tile_ordinal.isin(cfg['first_pair_ordinals'])]
        header=json.loads((MANIFEST/'wsi_header.json').read_text()); config_hash=file_sha256(MANIFEST/'inference_config.json')
        with openslide.OpenSlide(header['path']) as slide:
            for t in selected.to_dict('records'):
                complete=RESULT/'raw_tiles'/t['tile_id']/'complete.json'
                if complete.exists():
                    receipt=json.loads(complete.read_text());assert receipt['config_sha256']==config_hash and receipt['GPU_UUID']==uuid
                    assert receipt.get('runtime_id')==runtime_id,'incompatible_runtime_tile'
                    assert receipt['status']=='complete' and receipt['ordinal']==int(t['tile_ordinal'])
                    assert set(receipt['files'])=={'assets.npz','nuclei.parquet','tile.json'}
                    for name,h in receipt['files'].items():assert file_sha256(complete.parent/name)==h,('bad_resume_tile',t['tile_id'],name)
                    continue
                start=time.monotonic();rows,arrays=process_tile(slide,model,post,t)
                save_tile(t,rows,arrays,uuid,config_hash,runtime_id)
                print(json.dumps({'tile':t['tile_id'],'ordinal':t['tile_ordinal'],'raw':len(rows),'D_raw':sum(r['in_D'] for r in rows),'seconds':time.monotonic()-start}),flush=True)
    except BaseException:
        post.close(abort=True)
        raise
    else:
        post.close()
    write_json(RESULT/f'inference_slot{slot}{"_first_pair" if first_pair else ""}_{time.time_ns()}.json',{'UTC':now(),'status':'complete','GPU_UUID':uuid,'tiles':len(selected)})

def dedup():
    """Full spatial candidate search, legacy ordering, explicit edge/component ledger."""
    from scipy.spatial import cKDTree
    from shapely import from_wkb
    from shapely.strtree import STRtree
    tiles=pd.read_parquet(MANIFEST/'tiles.parquet');frames=[];receipts=[]
    coverage=json.loads((RESULT/'verification/coverage.json').read_text())
    assert coverage.get('passed') is True, 'real pixel-square coverage not verified'
    config_hash=file_sha256(MANIFEST/'inference_config.json')
    from .runtime_identity import require_runtime
    runtime_id=require_runtime()
    for t in tiles.itertuples(index=False):
        d=RESULT/'raw_tiles'/t.tile_id;r=json.loads((d/'complete.json').read_text());receipts.append(r)
        assert r.get('runtime_id')==runtime_id,'mixed runtime before dedup'
        assert r['config_sha256']==config_hash and r['ordinal']==t.tile_ordinal and r['status']=='complete'
        for name,h in r['files'].items():assert file_sha256(d/name)==h,('raw_tile_checksum',d/name)
        f=pd.read_parquet(d/'nuclei.parquet')
        if len(f):frames.append(f)
    if frames:
        all_raw=pd.concat(frames,ignore_index=True).sort_values('raw_id').reset_index(drop=True)
    else:
        all_raw=pd.DataFrame({k:pd.Series(dtype=v) for k,v in {'raw_id':'str','tile_id':'str','x_um':'float64','y_um':'float64',
          'in_D':'bool','raw_type':'int64','type_prob':'float64','contour_area_um2':'float64','contour_wkb':'object'}.items()})
    assert not all_raw.raw_id.duplicated().any()
    raw=all_raw[all_raw.in_D].reset_index(drop=True);xy=raw[['x_um','y_um']].to_numpy();n=len(raw)
    polygons=from_wkb(raw.contour_wkb.to_numpy());tree=STRtree(polygons)
    pairs=set(map(tuple,cKDTree(xy).query_pairs(3.,output_type='ndarray')))
    for i,p in enumerate(polygons):
        for j in tree.query(p):
            if j>i:pairs.add((i,int(j)))
    edges=[];matching=[];areas=raw.contour_area_um2.to_numpy();ids=raw.raw_id.to_numpy();tids=raw.tile_id.to_numpy()
    for i,j in sorted(pairs):
        if tids[i]==tids[j]:continue
        dist=float(np.linalg.norm(xy[i]-xy[j]));inter=float(polygons[i].intersection(polygons[j]).area)
        union=areas[i]+areas[j]-inter;iou=inter/union if union>0 else 0.;cm=dist<=3.;im=iou>=.2
        row=dict(a=i,b=j,raw_id_a=ids[i],raw_id_b=ids[j],distance_um=dist,contour_iou=iou,centroid_match=cm,iou_match=im,matching=cm or im,decision='not_matching',matching_order=-1)
        edges.append(row)
        if cm or im:matching.append(row)
    matching.sort(key=lambda r:(not(r['centroid_match'] and r['iou_match']),not r['iou_match'],-r['contour_iou'],r['distance_um'],r['raw_id_a'],r['raw_id_b']))
    parent=np.arange(n);sets={i:{tids[i]} for i in range(n)}
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    for order,e in enumerate(matching):
        a,b=find(e['a']),find(e['b']);e['matching_order']=order
        if a==b:e['decision']='already_connected';continue
        if sets[a]&sets[b]:e['decision']='reject_edge_same_tile_component_conflict';continue
        a,b=min(a,b),max(a,b);parent[b]=a;sets[a]|=sets.pop(b);e['decision']='merged'
    components=defaultdict(list)
    for i in range(n):components[find(i)].append(i)
    reps={};comp_rows=[];probs=raw.type_prob.to_numpy()
    for members in components.values():
        assert len({tids[i] for i in members})==len(members)
        rep=min(members,key=lambda i:(-probs[i],-areas[i],ids[i]))
        for i in members:reps[i]=rep
        comp_rows.append({'representative_raw_id':ids[rep],'component_size':len(members),'members':[ids[i] for i in members],'tile_ids':[tids[i] for i in members]})
    out=RESULT/'dedup';out.mkdir(exist_ok=True)
    atomic_table(out/'candidate_edges.parquet',pa.Table.from_pylist(edges))
    atomic_table(out/'components.parquet',pa.Table.from_pylist(comp_rows))
    rep_by_id={ids[i]:ids[j] for i,j in reps.items()}
    all_raw['representative_raw_id']=all_raw.raw_id.map(rep_by_id)
    all_raw['dedup_status']=np.where(all_raw.in_D,'D_member','D_outside_not_in_competition')
    all_raw['is_representative']=all_raw.raw_id.eq(all_raw.representative_raw_id)
    mapping=all_raw[['raw_id','tile_id','in_D','dedup_status','representative_raw_id','is_representative']]
    atomic_table(out/'raw_to_representative.parquet',pa.Table.from_pandas(mapping,preserve_index=False))
    representatives=all_raw[all_raw.is_representative].copy()
    atomic_table(out/'representatives.parquet',pa.Table.from_pandas(representatives,preserve_index=False))
    nodes=representatives[representatives.raw_type.isin(PARENT)].copy()
    nodes['cell_id']=nodes.raw_id;nodes['parent_type']=nodes.raw_type.map(PARENT)
    nodes=nodes.sort_values('cell_id').reset_index(drop=True)
    if nodes[['x_um','y_um']].duplicated().any():
        atomic_table(out/'duplicate_centroid_diagnostic.parquet',pa.Table.from_pandas(nodes[nodes[['x_um','y_um']].duplicated(keep=False)],preserve_index=False))
        raise RuntimeError('distinct representatives have duplicate centroid; no silent deletion/jitter')
    atomic_table(RESULT/'nodes.parquet',pa.Table.from_pandas(nodes,preserve_index=False))
    summary={'UTC':now(),'status':'complete','raw_nuclei':len(all_raw),'D_raw_nuclei':n,'outside_D_raw':len(all_raw)-n,
        'representatives':len(representatives),'eligible_nodes':len(nodes),'excluded_parent_representatives':len(representatives)-len(nodes),
        'candidates':len(edges),'matching_edges':len(matching),'edge_decisions':dict(Counter(e['decision'] for e in edges)),
        'component_conflict_policy':'reject_edge','candidate_complete_basis':'all D raw global KD distance pairs union all contour bounding-box intersection pairs; no nominal margin',
        'tile_count':len(tiles),'raw_type_counts':{str(k):int(v) for k,v in all_raw.raw_type.value_counts().items()}}
    write_json(out/'complete.json',summary)
    write_json(RESULT/'upstream_complete.json',{'status':'complete','complete':True,'wsi_id':WSI,
        'runtime_id':runtime_id,'D_coverage_complete':True,'raw_detection_complete':True,'deduplication_complete':True,'node_qualification_complete':True,
        'nodes_sha256':file_sha256(RESULT/'nodes.parquet'),'coverage_receipt':str(RESULT/'verification/coverage.json'),
        'coverage_sha256':file_sha256(RESULT/'verification/coverage.json'),'inference_config_sha256':config_hash,
        'dedup_receipt':str(out/'complete.json'),'raw_tiles':len(tiles),'summary':summary})
    print(json.dumps(summary),flush=True)
