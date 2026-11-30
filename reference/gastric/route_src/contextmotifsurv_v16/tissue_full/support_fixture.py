"""Exact support + host + uncolored opportunities, no real cell input."""
import sys
sys.path.insert(0, "src")


def main():
    import itertools, json, sqlite3, math
    from collections import Counter
    import numpy as np
    from scipy import ndimage
    from contextmotifsurv_v16.tissue_full import common as c
    from contextmotifsurv_v16.tissue_full.graphs import SCHEMA_SQL
    from contextmotifsurv_v16.v16_3l_geometry import build_window
    from contextmotifsurv_v16.tissue_full.compact import enumerate_compact, CompactReader
    from contextmotifsurv_v16.tissue_full.compact_support import (measure_compact_footprints, CompactMembershipQuery,
                                                           build_compact_junction_memberships, SupportFactorization)
    from contextmotifsurv_v16.tissue_full.membership import selection_manifest
    from contextmotifsurv_v16.tissue_full.opportunities import count_opportunities, enumerate_uncolored_opportunities
    out = c.RESULT / "verification/support_fixture"
    out.mkdir(parents=True, exist_ok=True)

    class Support:
        def __init__(self):
            self.array = np.full((940, 940), -1, np.int32)
            self.array[445:455, 440:900] = 0
            self.array[455:465, 440:680] = 1
            self.array[455:465, 680:900] = 2
            self.array[449:451, 700:702] = -1
            self.array[501, 500] = 3
            self.array[502, 501] = 4
            self.array[930, 938] = 5
            self.origin_px = (0, 0)
            self.shape = self.array.shape
            self.summary = {"support_pixels": int(np.sum(self.array >= 0))}
            self.task = {"wsi_id": "synthetic_support"}
        def read_global(self, y0, y1, x0, x1):
            result = np.full((y1-y0, x1-x0), -1, np.int32)
            ya, yb, xa, xb = max(0, y0), min(940, y1), max(0, x0), min(940, x1)
            if ya < yb and xa < xb:
                result[ya-y0:yb-y0, xa-x0:xb-x0] = self.array[ya:yb, xa:xb]
            return result

    support = Support()
    states = {0: 2, 1: 14, 2: 16, 3: 2, 4: 2, 5: 2}
    db = out / "graph.sqlite"
    if not db.exists():
        con = sqlite3.connect(db); con.executescript(SCHEMA_SQL)
        con.executemany("INSERT INTO regions VALUES(?,?,?,?)", [(i, "fixture_parent_"+str(i), s, int(np.sum(support.array==i))) for i,s in states.items()])
        for i,j in itertools.product(range(-1,3), repeat=2):
            box = (448*i,448*j,448*i+896,448*j+896); wid=f"{i},{j}"
            graph = build_window(support.read_global(box[1],box[3],box[0],box[2]), states, box)
            con.execute("INSERT INTO windows VALUES(?,?,?,?,?,?,?,?,?)", (wid,i,j,*box,"complete","{}"))
            con.executemany("INSERT INTO window_nodes VALUES(?,?,?)", [(wid,r,a) for r,a in graph["nodes"].items()])
            con.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?)", [(wid,e["a"],e["b"],e["relation"],e["length_px"],e["distance_sq"],e["witness_json"],wid+str(e["a"])+str(e["b"])) for e in graph["edges"]])
            for event in graph["junctions"]:
                key=json.dumps([event["x_px"],event["y_px"],event["region_ids"]])
                con.execute("INSERT OR IGNORE INTO junction_events VALUES(?,?,?,?)",(key,event["x_px"],event["y_px"],json.dumps(event["region_ids"])))
                con.execute("INSERT OR IGNORE INTO junction_windows VALUES(?,?)",(key,wid))
        con.commit(); con.close()
    con=sqlite3.connect(db)
    con.execute("INSERT OR REPLACE INTO graph_metadata VALUES('contract',?)",(json.dumps({"contract":c.RUN_ID,"graph_contract":"same_arm_parent_exact_D_C_P_v1","expected_windows":16}),))
    con.commit();con.close()
    task={"task_id":"synthetic/support", "arm":"G", "dictionary_id":"fixture", "state_assignment_id":"fixture"}
    enumerate_compact(db, task, out/"compact")
    build_compact_junction_memberships(db,out/"compact")
    measured=measure_compact_footprints(db,out/"compact",support,out/"support")
    reader=CompactReader(out/"compact")
    checked=0
    with CompactMembershipQuery(db,out/"compact",support,out/"support") as query:
        bbox=np.load(out/"support/footprint_bbox_px.npy",mmap_mode="r")
        for locus in reader.iter_loci():
            mask=np.zeros(support.shape,bool)
            for ordinal in locus["window_ordinals"]:
                w=reader.windows[ordinal]; xa,xb,ya,yb=max(0,w["x0"]),min(940,w["x1"]),max(0,w["y0"]),min(940,w["y1"])
                if xa<xb and ya<yb:
                    mask[ya:yb,xa:xb]|=np.isin(support.array[ya:yb,xa:xb],locus["region_ids"])
            yy,xx=np.nonzero(mask); lid=locus["locus_id"]
            assert int(query.footprint_area_px[lid])==len(xx)
            assert int(query.footprint_components[lid])==ndimage.label(mask)[1]
            assert bbox[lid].tolist()==[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
            checked+=1
        for atom in query.atoms:
            ids=query.get_atom_loci(atom["atom_id"])
            assert np.all(ids[:-1]<ids[1:])
            for lid in ids: assert atom["atom_id"] in query.get_locus_atom_ids(lid)
        outside=query.query_selected_primary_host(-.01,-.01,None)
        assert outside["status"]=="invalid_support"
        point=(220.0625,222.9375)
        members=query.query_memberships(*point)["memberships"]
        assert members and query.query_selected_primary_host(*point)["status"]=="primary_context_not_frozen"
        assert query.query_selected_primary_host(*point,selection_manifest("empty"))["status"]=="unassigned"
        one=selection_manifest("one",locus_keys=[members[0]["locus_key"]])
        assert query.query_selected_primary_host(*point,one)["status"]=="assigned"
        all_sel=selection_manifest("two",locus_keys=[r["locus_key"] for r in members])
        assert query.query_selected_primary_host(*point,all_sel)["status"]=="ambiguous"
        # Exact arbitrary point square and lower/upper boundary tests.
        assert query.query_memberships(250.499,250.999)["parent_id"]==3
        assert query.query_memberships(250.5,250.999)["status"]=="invalid_support"
        window=query.windows.pop(next(iter(query.windows)))
        query._membership_cache.cache_clear()
        # Deliberately drop a covering window, not an unrelated corner.
        px,py=map(lambda v:int(v*2),point)
        ci,cj=(px-query.base_x)//448,(py-query.base_y)//448
        removed=query.windows.pop((ci,cj))
        query._membership_cache.cache_clear()
        assert query.query_selected_primary_host(*point,one)["status"]=="input_unknown"
        query.windows[(ci,cj)]=removed; query.windows[(window["i"],window["j"])]=window
        query._membership_cache.cache_clear()

        def real_fixture_host(wsi,x,y,selected):
            return query.query_selected_primary_host(x,y,selected)
        cell_graph={"patient_id":"fixture","wsi_id":"synthetic_support","graph_id":"frozen_fixture",
                    "frozen":True,"complete":True,"exact_D_edges":True,"exact_D_nodes":True,
                    "cells":[{"cell_id":str(i),"x_um":point[0],"y_um":point[1],"color":i%2} for i in range(3)],
                    "edges":[["0","1"],["1","2"],["0","2"]]}
        result=count_opportunities([cell_graph,cell_graph],real_fixture_host,one)
        assert result["unique_opportunities"]==4 and result["assigned"]==4
        assert Counter(r["shape"] for r in result["opportunity_receipts"])=={"dyad":3,"triangle":1}
        recolored=json.loads(json.dumps(cell_graph))
        for cell in recolored["cells"]:cell["color"]="changed"
        changed=count_opportunities([recolored],real_fixture_host,one)
        assert result["slice_counts"]==changed["slice_counts"] and result["host_counts"]==changed["host_counts"]

    # Deliberately unequal slice totals: ratio of sums differs from mean F.
    def many_dyads(wsi,n,color):
        cells=[]; edges=[]
        for i in range(n):
            a,b=f"{i}a",f"{i}b";edges.append([a,b])
            cells += [{"cell_id":a,"x_um":i,"y_um":0,"color":color}, {"cell_id":b,"x_um":i,"y_um":0,"color":color}]
        return {"patient_id":"p","wsi_id":wsi,"graph_id":wsi,"frozen":True,"complete":True,"exact_D_edges":True,"exact_D_nodes":True,"cells":cells,"edges":edges}
    def fake_host(wsi,x,y,selection):
        return {"status":"assigned","host":{"type_key":"same_type","locus_key":"host_"+wsi}}
    large=count_opportunities([many_dyads("a",100,"A"),many_dyads("b",200,"B")],fake_host,{},colored_targets={"dyad":["unobserved_color"]})
    rows=large["patient_counts"]
    assert {r["Q"] for r in rows}=={300} and sorted(r["O"] for r in rows)==[0,100,200]
    assert all(r["status"] in ("measurable","measurable_zero") and r["O"]<=r["Q"] for r in rows)
    assert sorted(r["F"] for r in rows)==sorted([math.log2(.5/300.5),math.log2(100.5/200.5),math.log2(200.5/100.5)])
    assert next(r for r in rows if r["O"]==0)["status"]=="measurable_zero"
    low=count_opportunities([many_dyads("a",99,"A")],fake_host,{},colored_targets={"dyad":["unobserved_color"]})
    assert all(r["status"]=="Q_below_100" and r["F"] is None for r in low["patient_counts"])
    for status in ("ambiguous","unassigned","input_unknown","invalid_support","primary_context_not_frozen"):
        excluded=count_opportunities([many_dyads("a",1,"A")],lambda *args:{"status":status,"host":None},{})
        assert excluded["assigned"]==0 and excluded["exclusions"][0]["status"]==status
    missing=[]
    for status in ("background_absent","input_unknown","incomplete_sampling"):
        record={"patient_id":"p","wsi_id":"missing","type_key":"same_type","shape":"dyad","status":status}
        absent=count_opportunities([],fake_host,{},colored_targets={"dyad":["unobserved_color"]},source_contexts=[record])
        row=absent["patient_counts"][0]
        assert row["status"]==status and row["F"] is None
        assert (row["Q"],row["O"])==((0,0) if status=="background_absent" else (None,None))
        missing.append(row)
    c.write_json(c.RESULT/"verification/support_host_opportunities.json",{"status":"passed","loci_direct_raster_checked":checked,
                 "footprint":measured,"actual_synthetic_host_count":result,"color_changed_count":changed,
                 "aggregate_patient_counts":rows,"Q_below_100":low["patient_counts"],"missing_source_states":missing,
                 "checks":["exact_area_bbox_connectivity","both_membership_directions","arbitrary_half_open_floor",
                           "D_outside_precedence","unfrozen_vs_explicit_empty","missing_window_unknown","triangle_not_paths",
                           "duplicate_graph_no_extra_Q","colors_do_not_change_host_Q","same_type_distinct_hosts_aggregate",
                           "different_colors_shared_Q","O_le_Q","cross_slice_ratio_of_sums","measurable_O_zero_vs_low_Q",
                           "all_exclusions_separate"], "real_Q_O_F":"not_measured"})
    print({"status":"passed","loci":checked,"synthetic_opportunities":result["unique_opportunities"]},flush=True)


