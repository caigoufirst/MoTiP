"""Exact baseline-fixed multiset membership repetition for the 24-config panel.

Physical 0.5 um row intervals are overlaid without choosing a primary host.
Signature-pair areas retain every instance overlap in a factorized SQLite view,
so large nested motif families never need an in-memory cross product.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import groupby
import hashlib
import json
from pathlib import Path
import sqlite3

from .common import write_json

FAMILIES = tuple((v,n) for v in ("contact_only","proximity_only","typed_union") for n in (2,3))
CATEGORIES = ("only_same","same_plus_other","only_other","neither","input_unknown","lost_D")


def _json(value):
    return json.dumps(value,separators=(",",":"),sort_keys=True)


def overlay_baseline_runs(baseline, target):
    """Yield each baseline pixel once with its complete target D/membership."""
    target_rows = iter(groupby(target,key=lambda r:r["y_px"]))
    current = next(target_rows,None)
    for y,base_items in groupby(baseline,key=lambda r:r["y_px"]):
        while current is not None and current[0] < y:
            # Consume group before advancing the shared groupby iterator.
            for _ in current[1]: pass
            current = next(target_rows,None)
        targets = list(current[1]) if current is not None and current[0] == y else []
        if current is not None and current[0] == y: current = next(target_rows,None)
        position = 0
        for b in base_items:
            x,stop = int(b["x0_px"]),int(b["x1_px"])
            while position < len(targets) and targets[position]["x1_px"] <= x: position += 1
            while x < stop:
                if position == len(targets) or targets[position]["x0_px"] >= stop:
                    yield y,x,stop,b,None
                    break
                t = targets[position]
                if x < t["x0_px"]:
                    end = min(stop,int(t["x0_px"]))
                    yield y,x,end,b,None
                    x = end
                else:
                    end = min(stop,int(t["x1_px"]))
                    yield y,x,end,b,t
                    x = end
                    if x >= t["x1_px"]: position += 1


def _category(baseline_types,target_types):
    same = bool(baseline_types & target_types)
    other = bool(target_types - baseline_types)
    return "same_plus_other" if same and other else "only_same" if same else "only_other" if other else "neither"


def _schema(conn):
    conn.executescript("""
    CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE signatures(side TEXT,signature_id INTEGER,signature_hash TEXT,locus_keys_json TEXT,
        PRIMARY KEY(side,signature_id),UNIQUE(side,signature_hash));
    CREATE TABLE signature_loci(side TEXT,signature_id INTEGER,locus_key TEXT,
        PRIMARY KEY(side,signature_id,locus_key));
    CREATE TABLE locus_metadata(side TEXT,locus_key TEXT,type_key TEXT,view TEXT,node_count INTEGER,
        area_px INTEGER,x_moment2 INTEGER,y_moment2 INTEGER,PRIMARY KEY(side,locus_key));
    CREATE TABLE signature_moments(side TEXT,signature_id INTEGER,area_px INTEGER,x_moment2 INTEGER,y_moment2 INTEGER,
        PRIMARY KEY(side,signature_id));
    CREATE TABLE membership_overlap(baseline_signature INTEGER,target_signature INTEGER,
        target_status TEXT,area_px INTEGER,x_moment2 INTEGER,y_moment2 INTEGER,
        PRIMARY KEY(baseline_signature,target_signature,target_status));
    CREATE TABLE region_overlap(baseline_region INTEGER,target_region INTEGER,area_px INTEGER,
        PRIMARY KEY(baseline_region,target_region));
    CREATE TABLE window_region_overlap(window_id TEXT,baseline_region INTEGER,target_region INTEGER,
        area_px INTEGER,PRIMARY KEY(window_id,baseline_region,target_region));
    CREATE TABLE membership_retention(view TEXT,node_count INTEGER,baseline_type TEXT,
        category TEXT,area_px INTEGER,PRIMARY KEY(view,node_count,baseline_type,category));
    CREATE TABLE membership_multiplicity(view TEXT,node_count INTEGER,baseline_instances INTEGER,
        target_instances INTEGER,target_status TEXT,area_px INTEGER,
        PRIMARY KEY(view,node_count,baseline_instances,target_instances,target_status));
    CREATE TABLE graph_edge_retention(window_id TEXT,a INTEGER,b INTEGER,baseline_relation TEXT,
        baseline_states_json TEXT,target_relations_json TEXT,mapped_target_pairs INTEGER,
        target_same_colored_relation INTEGER,input_status TEXT);
    CREATE TABLE window_type_retention(window_id TEXT,view TEXT,node_count INTEGER,type_key TEXT,
        baseline_observations INTEGER,target_observations INTEGER,target_input_status TEXT,
        PRIMARY KEY(window_id,type_key));
    CREATE INDEX signature_loci_key ON signature_loci(side,locus_key,signature_id);
    CREATE VIEW instance_overlap AS
      SELECT b.locus_key AS baseline_locus,t.locus_key AS target_locus,
       SUM(o.area_px) AS overlap_area_px,SUM(o.x_moment2) AS overlap_x_moment2,
       SUM(o.y_moment2) AS overlap_y_moment2
      FROM membership_overlap o
      JOIN signature_loci b ON b.side='baseline' AND b.signature_id=o.baseline_signature
      JOIN signature_loci t ON t.side='target' AND t.signature_id=o.target_signature
      WHERE o.target_status='complete'
      GROUP BY b.locus_key,t.locus_key;
    CREATE VIEW instance_overlap_displacement AS
      SELECT x.*,b.view AS baseline_view,b.node_count AS baseline_node_count,
       t.view AS target_view,t.node_count AS target_node_count,
       b.type_key AS baseline_type,t.type_key AS target_type,
       b.area_px AS baseline_area_px,t.area_px AS target_area_px,
       1.0*x.overlap_area_px/(b.area_px+t.area_px-x.overlap_area_px) AS footprint_IoU,
       1.0*x.overlap_area_px/b.area_px AS baseline_overlap_fraction,
       1.0*x.overlap_area_px/t.area_px AS target_overlap_fraction,
       0.25*t.x_moment2/t.area_px-0.25*b.x_moment2/b.area_px AS centroid_dx_um,
       0.25*t.y_moment2/t.area_px-0.25*b.y_moment2/b.area_px AS centroid_dy_um
      FROM instance_overlap x
      JOIN locus_metadata b ON b.side='baseline' AND b.locus_key=x.baseline_locus
      JOIN locus_metadata t ON t.side='target' AND t.locus_key=x.target_locus;
    """)


class Accumulators:
    def __init__(self,conn,limit=50000):
        self.conn,self.limit = conn,limit
        self.overlap = defaultdict(lambda:[0,0,0])
        self.region = Counter()
        self.window_region = Counter()

    def flush(self):
        self.conn.executemany("INSERT INTO membership_overlap VALUES(?,?,?,?,?,?) ON CONFLICT DO UPDATE SET "
          "area_px=area_px+excluded.area_px,x_moment2=x_moment2+excluded.x_moment2,y_moment2=y_moment2+excluded.y_moment2",
          [(*k,*v) for k,v in self.overlap.items()])
        self.conn.executemany("INSERT INTO region_overlap VALUES(?,?,?) ON CONFLICT DO UPDATE SET area_px=area_px+excluded.area_px",
          [(*k,v) for k,v in self.region.items()])
        self.conn.executemany("INSERT INTO window_region_overlap VALUES(?,?,?,?) ON CONFLICT DO UPDATE SET area_px=area_px+excluded.area_px",
          [(*k,v) for k,v in self.window_region.items()])
        self.conn.commit()
        self.overlap.clear(); self.region.clear(); self.window_region.clear()


def compare_memberships(baseline_query,target_query,output_path,metadata=None):
    """Measure one same-patient/same-arm baseline vs shift using exact D runs."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True)
    if output_path.exists(): raise FileExistsError(output_path)
    conn = sqlite3.connect(str(output_path)); _schema(conn)
    conn.execute('PRAGMA temp_store=FILE')
    for k,v in (metadata or {}).items(): conn.execute("INSERT INTO metadata VALUES(?,?)",(k,_json(v)))
    signature_next={"baseline":0,"target":0}
    signature_moments=defaultdict(lambda:[0,0,0])
    queries={"baseline":baseline_query,"target":target_query}

    @lru_cache(maxsize=8192)
    def ensure_locus(side,key):
        exists=conn.execute("SELECT 1 FROM locus_metadata WHERE side=? AND locus_key=?",(side,key)).fetchone()
        if exists is None:
            locus=queries[side].get_locus(key)
            conn.execute("INSERT INTO locus_metadata VALUES(?,?,?,?,?,0,0,0)",
              (side,key,locus['type_key'],locus['view'],int(locus['node_count'])))

    @lru_cache(maxsize=2048)
    def signature(side,keys):
        encoded=_json(keys);digest=hashlib.sha256(encoded.encode()).hexdigest()
        row=conn.execute("SELECT signature_id,locus_keys_json FROM signatures WHERE side=? AND signature_hash=?",(side,digest)).fetchone()
        if row is not None:
            assert row[1]==encoded, 'signature digest collision'
            return row[0]
        sid=signature_next[side];signature_next[side]+=1
        conn.execute("INSERT INTO signatures VALUES(?,?,?,?)",(side,sid,digest,encoded))
        conn.executemany("INSERT INTO signature_loci VALUES(?,?,?)",[(side,sid,key) for key in keys])
        for key in keys:ensure_locus(side,key)
        return sid

    def flush_moments():
        conn.executemany("INSERT INTO signature_moments VALUES(?,?,?,?,?) ON CONFLICT DO UPDATE SET "
          "area_px=area_px+excluded.area_px,x_moment2=x_moment2+excluded.x_moment2,y_moment2=y_moment2+excluded.y_moment2",
          [(*key,*value) for key,value in signature_moments.items()])
        signature_moments.clear()

    signature("baseline",());signature("target",())
    # Fixed grid metadata are consulted without reading images or recomputing S.
    graph_conn = getattr(baseline_query,"conn",None)
    if graph_conn is None:
        graph_conn = sqlite3.connect(str(baseline_query.db_path))
    windows = list(graph_conn.execute("SELECT window_id,i,j,x0,y0,x1,y1 FROM windows"))
    grid = {(int(i),int(j)):(wid,int(x0),int(y0),int(x1),int(y1)) for wid,i,j,x0,y0,x1,y1 in windows}
    if windows:
        _,i,j,x0,y0,_,_ = windows[0]
        grid_origin_x,grid_origin_y = int(x0)-int(i)*448,int(y0)-int(j)*448
    else: grid_origin_x=grid_origin_y=0

    def windows_at(y,x0,x1):
        # A row run may cross anchor-cell boundaries.  Return exact clipped
        # lengths for all (at most four at a point) overlapping windows.
        j1=(y-grid_origin_y)//448
        i0=(x0-grid_origin_x)//448-1; i1=(x1-1-grid_origin_x)//448
        for j in (j1-1,j1):
            for i in range(i0,i1+1):
                w=grid.get((i,j))
                if w:
                    wid,wx0,wy0,wx1,wy1=w
                    length=min(x1,wx1)-max(x0,wx0)
                    if length>0 and wy0<=y<wy1: yield wid,length

    target_D = 0
    def target_runs():
        nonlocal target_D
        for r in target_query.iter_membership_runs():
            y,a,b=int(r["y_px"]),int(r["x0_px"]),int(r["x1_px"])
            length=b-a; target_D+=length
            sid=signature("target",tuple(r["locus_keys"]))
            value=signature_moments[("target",sid)]
            value[0]+=length;value[1]+=length*(a+b);value[2]+=length*(2*y+1)
            if len(signature_moments)>50000:flush_moments()
            yield r

    totals=Counter(); accum=Accumulators(conn)
    target_iterator=target_runs()
    for y,a,b,base,target in overlay_baseline_runs(baseline_query.iter_membership_runs(),target_iterator):
        length=b-a; totals["baseline_D_px"]+=length
        bk=signature("baseline",tuple(base["locus_keys"]))
        if target is None:
            tk,status,tr=0,"lost_D",-1
        else:
            tk=signature("target",tuple(target["locus_keys"]))
            status="complete" if target["input_status"]=="complete" and base["input_status"]=="complete" else "input_unknown"
            tr=int(target["region_id"]); totals["common_D_px"]+=length
        if base["input_status"]!="complete":status="input_unknown"
        totals[status+"_px"]+=length
        br=int(base["region_id"])
        value=accum.overlap[(bk,tk,status)];value[0]+=length;value[1]+=length*(a+b);value[2]+=length*(2*y+1)
        accum.region[(br,tr)]+=length
        if target is not None:
            for wid,width in windows_at(y,a,b):accum.window_region[(wid,br,tr)]+=width
        value=signature_moments[("baseline",bk)]
        value[0]+=length;value[1]+=length*(a+b);value[2]+=length*(2*y+1)
        if len(signature_moments)>50000:flush_moments()
        if len(accum.overlap)+len(accum.region)+len(accum.window_region)>=accum.limit:accum.flush()
    # The overlay may end before the target's final rows; finish target-only D
    # and target instance moments without adding them to the baseline denominator.
    for _ in target_iterator:pass
    accum.flush();flush_moments();totals["target_D_px"]=target_D
    totals["target_added_D_px"]=target_D-totals["common_D_px"]
    conn.execute("CREATE TEMP TABLE summed_locus_moments AS SELECT l.side,l.locus_key,SUM(m.area_px) AS area_px,"
      "SUM(m.x_moment2) AS x_moment2,SUM(m.y_moment2) AS y_moment2 FROM signature_loci l "
      "JOIN signature_moments m ON m.side=l.side AND m.signature_id=l.signature_id GROUP BY l.side,l.locus_key")
    conn.execute("CREATE INDEX summed_locus_keys ON summed_locus_moments(side,locus_key)")
    conn.execute("UPDATE locus_metadata AS l SET (area_px,x_moment2,y_moment2)=(SELECT area_px,x_moment2,y_moment2 "
      "FROM summed_locus_moments s WHERE s.side=l.side AND s.locus_key=l.locus_key)")
    conn.execute("DROP TABLE summed_locus_moments")
    conn.commit()

    @lru_cache(maxsize=4096)
    def signature_families(side,sid):
        result={family:(set(),0) for family in FAMILIES}
        rows=conn.execute("SELECT m.type_key,m.view,m.node_count,COUNT(*) FROM signature_loci s JOIN locus_metadata m "
          "ON m.side=s.side AND m.locus_key=s.locus_key WHERE s.side=? AND s.signature_id=? GROUP BY m.type_key,m.view,m.node_count",(side,sid))
        for kind,view,order,n in rows:
            family=(view,int(order));types,count=result[family];types.add(kind);result[family]=(types,count+n)
        return result

    retention=Counter(); multiplicity=Counter()
    for bs,ts,status,area in conn.execute("SELECT baseline_signature,target_signature,target_status,area_px FROM membership_overlap"):
        baseline=signature_families("baseline",bs); target=signature_families("target",ts)
        for family in FAMILIES:
            bt,bc=baseline[family];tt,tc=target[family]
            if not bt:continue
            category=status if status!="complete" else _category(bt,tt)
            retention[(*family,"__family_union__",category)]+=area
            multiplicity[(*family,bc,tc,status)]+=area
            for kind in bt:
                category=status if status!="complete" else _category({kind},tt)
                retention[(*family,kind,category)]+=area
    conn.executemany("INSERT INTO membership_retention VALUES(?,?,?,?,?)",[(*k,v) for k,v in retention.items()])
    conn.executemany("INSERT INTO membership_multiplicity VALUES(?,?,?,?,?,?)",[(*k,v) for k,v in multiplicity.items()])
    result={"status":"complete","physical_unit_um":0.5,"pixel_area_um2":0.25,"D":dict(totals),
       "baseline_footprint_is_fixed":True,"primary_host_used":False,"Q":"not_measured",
       "instance_pair_storage":"exact factorized signature-pair area and moments; query instance_overlap_displacement view",
       "instance_matching":"all positive physical overlaps; no region ID or state-index matching",
       "family_union_categories":{},"scientific_tolerance":None,"independent_patients":1}
    for family in FAMILIES:
        result["family_union_categories"][family[0]+":"+str(family[1])]={
          category:int(retention[(*family,"__family_union__",category)]) for category in CATEGORIES}
    conn.execute("INSERT INTO metadata VALUES('membership_summary',?)",(_json(result),));conn.commit();conn.close()
    write_json(output_path.with_suffix('.membership.json'),result)
    return result


def verify_pair_saved(baseline_db,target_db,repeat_db):
    """Cross-check independently produced footprint areas and exact denominators."""
    out=sqlite3.connect(str(repeat_db));checks={}
    for side,path in (("baseline",baseline_db),("target",target_db)):
        source=sqlite3.connect(str(path))
        areas=dict(source.execute('SELECT locus_key,footprint_area_px FROM loci'))
        got=dict(out.execute('SELECT locus_key,area_px FROM locus_metadata WHERE side=?',(side,)))
        checks[side+'_locus_count_exact']=set(areas)==set(got)
        checks[side+'_locus_footprint_area_exact']=all(got.get(k)==v for k,v in areas.items())
        region_area=source.execute('SELECT SUM(area_px) FROM regions').fetchone()[0] or 0
        if side=='baseline':
            counted=out.execute('SELECT SUM(area_px) FROM membership_overlap').fetchone()[0] or 0
        else:
            counted=out.execute("SELECT SUM(area_px) FROM signature_moments WHERE side='target'").fetchone()[0] or 0
        checks[side+'_D_counted_once']=counted==region_area
        if side=='baseline':
            for view,n in FAMILIES:
                source_area=source.execute("SELECT SUM(area_px) FROM membership_overlap_summary WHERE scope='within_family' "
                  "AND view=? AND node_count=? AND pattern IN ('single','multiple')",(view,n)).fetchone()[0] or 0
                retention_area=out.execute("SELECT SUM(area_px) FROM membership_retention WHERE view=? AND node_count=? "
                  "AND baseline_type='__family_union__'",(view,n)).fetchone()[0] or 0
                checks[f'{view}_{n}_baseline_union_category_partition']=source_area==retention_area
        source.close()
    result={'passed':all(checks.values()),'checks':checks,
      'scope':'two independent exact row reductions agree; footprint counts are not Q'}
    out.execute("INSERT OR REPLACE INTO metadata VALUES('verification',?)",(_json(result),));out.commit();out.close()
    write_json(Path(repeat_db).with_suffix('.verification.json'),result)
    if not result['passed']:raise AssertionError(result)
    return result


def compare_graphs(baseline_db,target_db,repeat_db):
    """Same physical windows, all region-overlap mapped edge alternatives."""
    b=sqlite3.connect(str(baseline_db));t=sqlite3.connect(str(target_db));out=sqlite3.connect(str(repeat_db))
    base_states=dict(b.execute("SELECT region_id,state FROM regions"));target_states=dict(t.execute("SELECT region_id,state FROM regions"))
    target_windows={(int(i),int(j)):(wid,status) for wid,i,j,status in t.execute("SELECT window_id,i,j,status FROM windows")}
    target_graph_complete=t.execute("SELECT 1 FROM graph_metadata WHERE key='graph_complete'").fetchone() is not None
    counts=Counter(); edge_rows=[];type_rows=[]
    for bw,i,j,bs in b.execute("SELECT window_id,i,j,status FROM windows ORDER BY j,i"):
        tw,ts=target_windows.get((int(i),int(j)),(None,"complete" if target_graph_complete else "not_observed"))
        status="complete" if bs==ts=="complete" else "input_unknown"
        target_edges={} if tw is None else {(int(a),int(c)):rel for a,c,rel in t.execute("SELECT a,b,relation FROM edges WHERE window_id=?",(tw,))}
        mapping=defaultdict(set)
        for br,tr,area in out.execute("SELECT baseline_region,target_region,area_px FROM window_region_overlap WHERE window_id=?",(bw,)):
            if area>0:mapping[int(br)].add(int(tr))
        for a,c,relation in b.execute("SELECT a,b,relation FROM edges WHERE window_id=?",(bw,)):
            choices=Counter(); same_colored=False;seen_pairs=set()
            for u in mapping[a]:
                for v in mapping[c]:
                    pair=tuple(sorted((u,v)))
                    r="collapsed_same_region" if u==v else target_edges.get(pair,"none")
                    if pair not in seen_pairs:
                        choices[r]+=1;seen_pairs.add(pair)
                    if r==relation and (target_states[u],target_states[v])==(base_states[a],base_states[c]):same_colored=True
            if not choices:choices["endpoint_no_overlap"]=1
            edge_rows.append((bw,a,c,relation,_json([base_states[a],base_states[c]]),_json(choices),sum(choices.values()),int(same_colored),status))
            counts[relation+"_baseline_edges"]+=1
            if same_colored:counts[relation+"_with_same_colored_relation_overlap"]+=1
        base_types={key:(view,n,count) for key,view,n,count in b.execute("SELECT type_key,view,node_count,COUNT(*) FROM window_graphlet_observations WHERE window_id=? GROUP BY type_key",(bw,))}
        target_types={} if tw is None else {key:(view,n,count) for key,view,n,count in t.execute("SELECT type_key,view,node_count,COUNT(*) FROM window_graphlet_observations WHERE window_id=? GROUP BY type_key",(tw,))}
        for key in base_types.keys()|target_types.keys():
            view,n,_=(base_types.get(key) or target_types[key])
            type_rows.append((bw,view,n,key,base_types.get(key,(None,None,0))[2],target_types.get(key,(None,None,0))[2],status))
        if len(edge_rows)+len(type_rows)>20000:
            out.executemany("INSERT INTO graph_edge_retention VALUES(?,?,?,?,?,?,?,?,?)",edge_rows);edge_rows=[]
            out.executemany("INSERT INTO window_type_retention VALUES(?,?,?,?,?,?,?)",type_rows);type_rows=[];out.commit()
    out.executemany("INSERT INTO graph_edge_retention VALUES(?,?,?,?,?,?,?,?,?)",edge_rows)
    out.executemany("INSERT INTO window_type_retention VALUES(?,?,?,?,?,?,?)",type_rows)
    summary={"status":"complete","edge_observation_counts":dict(counts),
      "edge_endpoint_mapping":"all positive in-window physical region support overlaps; allows split/merge",
      "interpretation":"overlap alternatives are descriptive; not a unique biological edge match",
      "window_type_presence":"same global anchor i,j; exact state schema/view/typed graph key; no host labels"}
    out.execute("INSERT INTO metadata VALUES('graph_summary',?)",(_json(summary),));out.commit()
    b.close();t.close();out.close();write_json(Path(repeat_db).with_suffix('.graph.json'),summary)
    return summary


def run_pair(baseline_dir,target_dir,output_dir):
    """Same-config engineering recovery has an explicit retained attempt path."""
    from .common import now
    from .components import ComponentSupport
    from .membership import MembershipQuery
    import traceback
    baseline_dir,target_dir,output_dir=map(Path,(baseline_dir,target_dir,output_dir))
    output_dir.mkdir(parents=True,exist_ok=True)
    if (output_dir/'complete.json').exists():
        return json.loads((output_dir/'complete.json').read_text())
    attempts=output_dir/'attempts';attempts.mkdir(exist_ok=True)
    attempt=attempts/f'attempt{len(list(attempts.glob("attempt*")))+1:03d}'
    attempt.mkdir()
    receipt={"started_UTC":now(),"baseline_dir":str(baseline_dir),"target_dir":str(target_dir),
      "status":"running","scientific_configuration":"fixed V16-3K; no parameter changes"}
    write_json(attempt/'status.json',receipt)
    bmeta=json.loads((baseline_dir/'complete.json').read_text())
    tmeta=json.loads((target_dir/'complete.json').read_text())
    assert bmeta['task']['patient_id']==tmeta['task']['patient_id']
    assert bmeta['task']['arm']==tmeta['task']['arm']
    assert bmeta['task']['kind']=='baseline' and tmeta['task']['kind']=='shift'
    database=attempt/'repeat.sqlite'
    try:
        with MembershipQuery(baseline_dir/'graph.sqlite',ComponentSupport(baseline_dir/'components')) as bq, \
             MembershipQuery(target_dir/'graph.sqlite',ComponentSupport(target_dir/'components')) as tq:
            membership=compare_memberships(bq,tq,database,{"baseline":bmeta['task'],"target":tmeta['task']})
        graph=compare_graphs(baseline_dir/'graph.sqlite',target_dir/'graph.sqlite',database)
        verification=verify_pair_saved(baseline_dir/'graph.sqlite',target_dir/'graph.sqlite',database)
        # D areas must agree with the already completed component source.
        with sqlite3.connect(baseline_dir/'graph.sqlite') as db:
            baseline_D=db.execute('SELECT SUM(area_px) FROM regions').fetchone()[0] or 0
        with sqlite3.connect(target_dir/'graph.sqlite') as db:
            target_D=db.execute('SELECT SUM(area_px) FROM regions').fetchone()[0] or 0
        assert membership['D']['baseline_D_px']==baseline_D
        assert membership['D']['target_D_px']==target_D
        receipt.update(status="complete",completed_UTC=now(),database=str(database),membership=membership,graph=graph,verification=verification)
        write_json(attempt/'status.json',receipt);write_json(output_dir/'complete.json',receipt)
        return receipt
    except BaseException as exc:
        receipt.update(status="failed",completed_UTC=now(),error=repr(exc),traceback=traceback.format_exc())
        write_json(attempt/'status.json',receipt)
        raise


def verify_overlay():
    """Non-mirroring pixel dictionary oracle for exact interval accounting."""
    def r(y,a,b,region,keys=()):return {"y_px":y,"x0_px":a,"x1_px":b,"region_id":region,"locus_keys":keys,"input_status":"complete"}
    baseline=[r(0,0,3,1,("A",)),r(0,5,8,2,("A","B")),r(2,0,2,1,("A",))]
    target=[r(-1,0,2,1),r(0,1,2,7,("A",)),r(0,2,6,8,("A","C")),r(1,0,5,4),r(2,1,3,9,("C",)),r(3,0,2,4)]
    expected={}
    target_pixels={(x,q["y_px"]):q for q in target for x in range(q["x0_px"],q["x1_px"])}
    for q in baseline:
        for x in range(q["x0_px"],q["x1_px"]):
            target_record=target_pixels.get((x,q["y_px"]))
            expected[(x,q["y_px"])]=(q["region_id"],None if target_record is None else target_record["region_id"])
    got={}
    for y,a,b,left,right in overlay_baseline_runs(iter(baseline),iter(target)):
        for x in range(a,b):
            assert (x,y) not in got
            got[(x,y)]=(left["region_id"],None if right is None else right["region_id"])
    assert got==expected
    assert _category({"A"},{"A"})=="only_same"
    assert _category({"A"},{"A","B"})=="same_plus_other"
    assert _category({"A"},{"B"})=="only_other"
    assert _category({"A"},set())=="neither"
    return {"passed":True,"baseline_pixels":len(got),"scope":"synthetic exact interval overlay and complete type-set categories"}


def verify_comparison(output_dir):
    """Compare persisted signature accounting against a direct pixel oracle."""
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    class FixtureQuery:
        def __init__(self,side,runs):
            self.runs=runs;self.conn=sqlite3.connect(":memory:")
            self.conn.execute("CREATE TABLE windows(window_id TEXT,i INTEGER,j INTEGER,x0 INTEGER,y0 INTEGER,x1 INTEGER,y1 INTEGER)")
            self.conn.execute("INSERT INTO windows VALUES('0,0',0,0,0,0,896,896)")
            self.side=side
        def iter_membership_runs(self):yield from self.runs
        def get_locus(self,key):return {"type_key":key.split('_')[0],"view":"typed_union","node_count":2}
    def r(y,a,b,region,keys=(),status="complete"):
        return {"y_px":y,"x0_px":a,"x1_px":b,"region_id":region,"locus_keys":tuple(keys),"input_status":status}
    baseline=[r(0,0,3,1,("A_b",)),r(0,5,8,2,("A_b","B_b")),r(2,0,2,1,("A_b",))]
    target=[r(-1,0,2,1),r(0,1,2,7,("A_t",)),r(0,2,6,8,("A_t","C_t")),
            r(1,0,5,4),r(2,1,3,9,("C_t",)),r(3,0,2,4)]
    bq,tq=FixtureQuery("baseline",baseline),FixtureQuery("target",target)
    out=output_dir/'repeat_fixture.sqlite'
    if out.exists():out.unlink()
    summary=compare_memberships(bq,tq,out,{"scope":"synthetic fixture"})
    target_pixels={(x,q["y_px"]):q for q in target for x in range(q["x0_px"],q["x1_px"])}
    baseline_pixels={(x,q["y_px"]):q for q in baseline for x in range(q["x0_px"],q["x1_px"])}
    expected_retention=Counter();expected_pairs=Counter();expected_moments={}
    for side,pixels in (("baseline",baseline_pixels),("target",target_pixels)):
        for (x,y),q in pixels.items():
            for key in q["locus_keys"]:
                value=expected_moments.setdefault((side,key),[0,0,0]);value[0]+=1;value[1]+=2*x+1;value[2]+=2*y+1
    for point,q in baseline_pixels.items():
        target_q=target_pixels.get(point)
        bt={x.split('_')[0] for x in q["locus_keys"]}
        tt=set() if target_q is None else {x.split('_')[0] for x in target_q["locus_keys"]}
        if bt:expected_retention["lost_D" if target_q is None else _category(bt,tt)]+=1
        if target_q:
            for bk in q["locus_keys"]:
                for tk in target_q["locus_keys"]:expected_pairs[(bk,tk)]+=1
    db=sqlite3.connect(out)
    actual_pairs={(a,b):n for a,b,n in db.execute("SELECT baseline_locus,target_locus,overlap_area_px FROM instance_overlap")}
    actual_moments={(s,k):[n,x,y] for s,k,n,x,y in db.execute("SELECT side,locus_key,area_px,x_moment2,y_moment2 FROM locus_metadata")}
    actual_retention={c:n for c,n in db.execute("SELECT category,area_px FROM membership_retention WHERE baseline_type='__family_union__'")}
    assert actual_pairs==expected_pairs
    assert actual_moments==expected_moments
    assert actual_retention==expected_retention
    assert summary["D"]["baseline_D_px"]==len(baseline_pixels)
    assert summary["D"]["target_D_px"]==len(target_pixels)
    db.close();bq.conn.close();tq.conn.close()
    result={"passed":True,"checks":["one baseline pixel counted once","complete type-set categories",
      "factorized all-instance pair areas","full target areas beyond baseline bbox","exact centroid moments"],
      "instance_pairs":len(actual_pairs),"scope":"synthetic engineering fixture only"}
    write_json(output_dir/'repeat_fixture.json',result)
    return result
