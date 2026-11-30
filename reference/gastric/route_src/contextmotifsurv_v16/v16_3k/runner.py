"""Resumable fixed-scope driver. Graph commits precede graphlet enumeration."""
import sqlite3, json, math, hashlib, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from . import common as c
from .graph_fast import build_window
from .witness import encode_witness, CODEC

def graph_schema(conn):
    conn.executescript('''
    PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
    CREATE TABLE IF NOT EXISTS regions(region_id INTEGER PRIMARY KEY,region_key TEXT UNIQUE,state INTEGER,parent_region_id INTEGER,area_px INTEGER);
    CREATE TABLE IF NOT EXISTS windows(window_id TEXT PRIMARY KEY,i INTEGER,j INTEGER,x0 INTEGER,y0 INTEGER,x1 INTEGER,y1 INTEGER,status TEXT,completeness_json TEXT);
    CREATE TABLE IF NOT EXISTS window_nodes(window_id TEXT,region_id INTEGER,area_px INTEGER,PRIMARY KEY(window_id,region_id));
    CREATE TABLE IF NOT EXISTS edges(window_id TEXT,a INTEGER,b INTEGER,relation TEXT,length_px REAL,distance_sq INTEGER,witness_json TEXT,PRIMARY KEY(window_id,a,b));
    CREATE TABLE IF NOT EXISTS junction_events(junction_key TEXT PRIMARY KEY,x_px INTEGER,y_px INTEGER,region_ids_json TEXT);
    CREATE TABLE IF NOT EXISTS junction_windows(junction_key TEXT,window_id TEXT,PRIMARY KEY(junction_key,window_id));
    CREATE TABLE IF NOT EXISTS graph_metadata(key TEXT PRIMARY KEY,value TEXT);
    ''')

def hashkey(value): return hashlib.sha256(value.encode()).hexdigest()

def build_graph(task,region_dir,out_dir,shard_index=0,shard_count=1):
    from .components import ComponentSupport
    support=ComponentSupport(region_dir)
    frame=pd.read_parquet(Path(region_dir)/'regions.parquet')
    states=dict(zip(frame.region_id.astype(int),frame.state.astype(int)))
    db=Path(out_dir)/'graph.sqlite'; conn=sqlite3.connect(db,timeout=120); graph_schema(conn)
    conn.executemany('INSERT OR IGNORE INTO regions VALUES (?,?,?,?,?)',
       [(int(r.region_id),str(r.region_key),int(r.state),int(r.parent_region_id),int(r.support_pixels)) for r in frame.itertuples()])
    from ..v16_3.spatial import load_prepared
    prepared=load_prepared(task['prepared_dir'])
    origin=np.rint(np.asarray(prepared.support.origin)*2).astype(int)
    assert np.array_equal(origin,np.asarray(prepared.support.origin)*2)
    baseline_origin=task.get('baseline_origin_um',[task.get('baseline_origin_x_um',0),task.get('baseline_origin_y_um',0)])
    if isinstance(baseline_origin,str): baseline_origin=json.loads(baseline_origin)
    base=np.rint(np.asarray(baseline_origin)*2).astype(int)
    minx,miny,maxx,maxy=map(int,support.support_bbox_px)
    # center = baseline_origin + 224px + 448px*(i,j), width=896px.
    imin=math.floor((minx-int(base[0])-672)/448)+1
    imax=math.ceil((maxx-int(base[0])+224)/448)-1
    jmin=math.floor((miny-int(base[1])-672)/448)+1
    jmax=math.ceil((maxy-int(base[1])+224)/448)-1
    done={r[0] for r in conn.execute("SELECT window_id FROM windows WHERE status='complete'")}
    total=(imax-imin+1)*(jmax-jmin+1); started=time.monotonic(); n=0
    task_id=task.get('arm_config_id',task.get('config_id',task['task_id'])); arm=task['arm']
    meta={'task':task,'region_dir':str(region_dir),'coordinate_unit_um':.5,'origin_px':origin.tolist(),
          'baseline_origin_px':base.tolist(),'support_bbox_px':[minx,miny,maxx,maxy],
          'window_bounds_index':[imin,jmin,imax,jmax],'expected_windows':total,
          'absence_semantics':'none only for complete windows; >224 pixel distance exact or bbox exclusion',
          'support_query':'ComponentSupport.read(y0,y1,x0,x1), acquisition-relative integers'}
    conn.execute('INSERT OR REPLACE INTO graph_metadata VALUES (?,?)',('contract',json.dumps(meta))); conn.commit()
    conn.execute('INSERT OR REPLACE INTO graph_metadata VALUES (?,?)',('witness_codec',json.dumps({'codec':CODEC,'legacy_TEXT_allowed':True,'logical_bytes_unchanged':True}))); conn.commit()
    for j in range(jmin,jmax+1):
        for i in range(imin,imax+1):
            if ((j-jmin)*(imax-imin+1)+(i-imin))%shard_count!=shard_index:
                continue
            if (c.RESULT/'engineering_checkpoint_requested.json').exists():
                conn.execute('PRAGMA wal_checkpoint(TRUNCATE)'); conn.close()
                raise RuntimeError('engineering checkpoint requested; committed windows preserved for same-configuration recovery')
            wid=f'{i},{j}'
            if wid in done: continue
            x0=int(base[0])-224+448*i; y0=int(base[1])-224+448*j
            box=(x0,y0,x0+896,y0+896)
            array=support.read(y0-int(origin[1]),y0+896-int(origin[1]),x0-int(origin[0]),x0+896-int(origin[0]))
            result=build_window(array,states,box)
            with conn:
                conn.execute('INSERT OR REPLACE INTO windows VALUES (?,?,?,?,?,?,?,?,?)',
                    (wid,i,j,*box,'complete',json.dumps(result['completeness'])))
                conn.executemany('INSERT OR REPLACE INTO window_nodes VALUES (?,?,?)',[(wid,r,a) for r,a in result['nodes'].items()])
                conn.executemany('INSERT OR REPLACE INTO edges VALUES (?,?,?,?,?,?,?)',
                    [(wid,e['a'],e['b'],e['relation'],e['length_px'],e['distance_sq'],encode_witness(e['witness_json'])) for e in result['edges']])
                for event in result['junctions']:
                    nodes=json.dumps(event['region_ids'],separators=(',',':'))
                    key=hashkey(f'{task_id}|{arm}|{event["x_px"]}|{event["y_px"]}|{nodes}')
                    conn.execute('INSERT OR IGNORE INTO junction_events VALUES (?,?,?,?)',(key,event['x_px'],event['y_px'],nodes))
                    conn.execute('INSERT OR IGNORE INTO junction_windows VALUES (?,?)',(key,wid))
            n+=1
            if n%100==0:
                actual=conn.execute("SELECT COUNT(*) FROM windows WHERE status='complete'").fetchone()[0]
                c.write_json(Path(out_dir)/f'progress_shard{shard_index}.json',{'stage':'graph','complete_windows_all_shards':actual,'shard_complete_since_launch':n,'shard_index':shard_index,'shard_count':shard_count,'total_windows':total,'wall_seconds':time.monotonic()-started,'UTC':c.now()})
    actual=conn.execute("SELECT COUNT(*) FROM windows WHERE status='complete'").fetchone()[0]
    if shard_count==1: assert actual==total
    if actual==total:
        conn.execute('INSERT OR REPLACE INTO graph_metadata VALUES (?,?)',('graph_complete',json.dumps({'UTC':c.now(),'windows':total}))); conn.commit()
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)'); conn.close()
    return db,support

def graph_shard(task,index,count):
    if (c.RESULT/'user_scope_pause.json').exists():
        raise RuntimeError('Production paused by explicit user scope decision; preserve existing cache and audit only')
    out=Path(task['output_dir'])
    region_dir=out/'components'
    attempt=out/'graph_shard_attempts'/f'{index}.{time.time_ns()}.json'
    c.write_json(attempt,{'status':'running','UTC':c.now(),'index':index,'count':count,'task':task['task_id']})
    try:
        db,_=build_graph(task,region_dir,out,index,count)
        c.write_json(attempt,{'status':'complete','UTC':c.now(),'index':index,'count':count,'task':task['task_id'],'graph':str(db)})
    except BaseException as exc:
        c.write_json(attempt,{'status':'failed','UTC':c.now(),'index':index,'count':count,'task':task['task_id'],'error':repr(exc)})
        raise

def junction_memberships(db):
    con=sqlite3.connect(db)
    con.execute('CREATE TABLE IF NOT EXISTS junction_motif_memberships(junction_key TEXT,observation_key TEXT,locus_key TEXT,PRIMARY KEY(junction_key,observation_key))')
    for jk,nodes,wid in con.execute('SELECT e.junction_key,e.region_ids_json,w.window_id FROM junction_events e JOIN junction_windows w USING(junction_key)'):
        ids=sorted(json.loads(nodes))
        for ok,rids in con.execute("SELECT observation_key,region_ids_json FROM window_graphlet_observations WHERE window_id=? AND node_count=3 AND view IN ('contact_only','typed_union')",(wid,)):
            if sorted(json.loads(rids))==ids:
                lk=con.execute('SELECT locus_key FROM locus_observations WHERE observation_key=?',(ok,)).fetchone()[0]
                con.execute('INSERT OR IGNORE INTO junction_motif_memberships VALUES (?,?,?)',(jk,ok,lk))
    con.commit(); con.close()

def run_task(task):
    if (c.RESULT/'user_scope_pause.json').exists():
        raise RuntimeError('Production paused by explicit user scope decision; preserve existing cache and audit only')
    from .components import build_d_components,build_regions
    from .compact import enumerate_compact
    task_id=task.get('arm_config_id',task.get('config_id',task['task_id']))
    out=Path(task.get('output_dir',str(c.RESULT/'tasks'/task_id))); out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists(): return c.read_json(out/'complete.json')
    attempt_dir=out/'attempts'; attempt_dir.mkdir(exist_ok=True)
    attempt=attempt_dir/f'attempt{len(list(attempt_dir.glob("*.json")))+1:03d}.json'
    stamp=c.now(); c.write_json(attempt,{'status':'running','UTC':stamp,'task':task})
    try:
        d_id=task.get('d_id',task.get('acquisition_id',task['task_id']))
        d_dir=Path(task.get('d_dir',str(c.RESULT/'shared_D'/str(d_id))))
        build_d_components(task,d_dir)
        region_dir=out/'components'; build_regions(task,d_dir,region_dir)
        db,support=build_graph(task,region_dir,out)
        c.write_json(out/'graph_complete.json',{'UTC':c.now(),'graph':str(db),'task':task,'region_dir':str(region_dir),'status':'graph_complete'})
        summary=enumerate_compact(db,task,out/'compact')
        from .compact_support import build_compact_junction_memberships
        junction_mapping=build_compact_junction_memberships(db,out/'compact')
        if task['patient_id'] in c.PANEL:
            if (out/'footprints'/'complete.json').exists():
                measurement=c.read_json(out/'footprints'/'complete.json')
            else:
                from .compact_support import build_support_factorization
                from .compact_support_parallel import measure_footprint_shards,merge_footprint_shards
                build_support_factorization(db,out/'compact',support,out/'footprints')
                measure_footprint_shards(out/'compact',out/'footprints',out/'footprints',range(len(summary['locus_shards'])))
                measurement=merge_footprint_shards(db,out/'compact',out/'footprints',out/'footprints')
        else: measurement={'status':'queryable_reference','area':'not_measured'}
        receipt={'status':'complete','task_id':task_id,'task':task,'graph':str(db),'region_dir':str(region_dir),
                 'motifs':summary,'junction_mapping':junction_mapping,'footprint':measurement,'started_UTC':stamp,'completed_UTC':c.now()}
        c.write_json(out/'complete.json',receipt); c.write_json(attempt,receipt); return receipt
    except BaseException as exc:
        c.write_json(attempt,{'status':'failed','started_UTC':stamp,'UTC':c.now(),'error':repr(exc),'traceback':traceback.format_exc(),'task':task,'recovery':'same_fixed_configuration'})
        raise
