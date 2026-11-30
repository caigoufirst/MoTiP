"""Fresh-run software, pure-source provenance and independent geometry oracles."""
from tissue_engine import *
import scipy,platform

def main():
    root=Path('/data/yixuandai/project/routes/contextmotifsurv_v1_6/src/contextmotifsurv_v16')
    paths=[root/p for p in ['v16_3l_geometry.py','v16_3k/graph.py','v16_3/spatial.py','tissue_full/inputs.py','tissue_full/graphs.py','tissue_full/compact.py']]
    js(OUT/'code_provenance.json',dict(sources={str(p):sha(track(p)) for p in paths},copy_strategy='isolated pure functions; original runtime modules never imported'))
    js(OUT/'environment.json',dict(python=sys.version,executable=sys.executable,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,pyarrow=pa.__version__,shapely=shapely.__version__,GEOS=shapely.geos_version_string,platform=platform.platform(),BLAS_threads=1,semantic_dictionary='v16_2i_full_P356_seed011'))
    if not (OUT/'implementation_failure_history.json').exists():
        js(OUT/'implementation_failure_history.json',dict(events=[],historical_repairs_carried_by_this_engine=['validate actual probe:S<integer> assignment keys','retain original complete-parent raster-run query convention at exactly 224px, including candidate-missing cases'],unresolved_status='awaiting_all_six_final_zero_sham_gates'))
    rng=np.random.default_rng(2026101704)
    for _ in range(1000):
        a=rng.integers(-500,500,(rng.integers(1,12),4));b=rng.integers(-500,500,(rng.integers(1,12),4))
        a=np.c_[np.minimum(a[:,:2],a[:,2:]),np.maximum(a[:,:2],a[:,2:])+1];b=np.c_[np.minimum(b[:,:2],b[:,2:]),np.maximum(b[:,:2],b[:,2:])+1]
        expected=min(rect_witness(x,y)[0] for x in a for y in b);actual=nearest_minimum(a,b,224)
        assert (actual is None)==(expected>224**2)
        if actual:assert actual[0]==expected
    js(OUT/'EXACT_DISTANCE_EQUIVALENCE.json',dict(passed=True,exhaustive_rectangle_pair_oracle_layouts=1000,candidate_distances_evaluated_as_integers=True,real_original_boundary_convention_must_be_replayed=True))
    rng=np.random.default_rng(2026101705)
    for trial in range(200):
        labels=rng.integers(-1,4,(24,32),dtype=np.int32);parts=defaultdict(list)
        for y in range(0,24,8):
            for x in range(0,32,8):
                for rid,rect in rectangles_by_region(labels[y:y+8,x:x+8],(x,y,x+8,y+8)).items():parts[rid].append(rect)
        expected=rectangles_by_region(labels,(0,0,32,24))
        for rid,rect in expected.items():assert np.array_equal(coalesced_union_rectangles(parts[rid]),rect)
    js(OUT/'UNION_RUN_EQUIVALENCE.json',dict(passed=True,random_complete_label_layouts=200,original_raster_run_decomposition_and_order_exact=True))
    say('INITIAL_AUDITS_COMPLETE',distance_layouts=1000,run_decomposition_layouts=200)

if __name__=='__main__':main()
