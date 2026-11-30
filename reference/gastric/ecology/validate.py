"""Targeted scientific fixtures and independent sentinel checks; never production patients."""
from runtime import *
from modules import *
from roles import fit_branch,apply_branch,learn_roles,assign_roles
from learning import pca_fit

def run_checks():
    checks=[]
    raw=dict(window_area_um2=np.array([100.,200.]),window_locus_equivalents=np.column_stack([np.array([.25,1.75]),np.zeros((2,8))]),
        locus_counts=np.r_[2.,np.zeros(8)],groups=[(str(i),'shape') for i in range(9)])
    dictionary=dict(leaf_to_module=np.array([0,1]),module_keys=['M:S00','M:S01','OTHER'])
    blocks,mm=module_features(raw,np.eye(2),np.array([[0,1]]),dictionary)
    assert np.array_equal(mm['N'][:,0],[.25,1.75,0]) and np.allclose(mm['D_per_mm2'][:2,0],[2500.,8750.])
    assert np.isnan(mm['D_per_mm2'][2]).all() and np.array_equal(mm['D_per_mm2'][:2,1:],np.zeros((2,8)))
    assert mm['density_status'][2][0]=='no_module' and mm['density_status'][0][1]=='measurable_zero'
    assert np.array_equal(np.floor_divide(np.array([-3,-2,-1,0,1,2]),2),[-2,-1,-1,0,0,1])
    checks.append('fractional_locus_density_zero_absent_and_negative_grid_indices')
    unknown=dict(raw,window_locus_equivalents=raw['window_locus_equivalents'].copy())
    unknown['window_locus_equivalents'][0,0]=np.nan
    try:module_features(unknown,np.eye(2),np.array([[0,1]]),dictionary)
    except AssertionError as error:assert 'input_unknown' in str(error)
    else:raise AssertionError('unknown input was not rejected')
    checks.append('input_unknown_is_rejected_not_encoded_as_zero_or_module_absence')
    # Independently evaluate every ordered W edge in the specified spatial formula.
    rng=np.random.default_rng(27);p=rng.dirichlet(np.ones(4),size=30);edges=np.array([[i,i+1] for i in range(29)])
    c=correlation(p,edges);x=p-p.mean(0);expected=np.empty((4,4))
    for s in range(4):
        for t in range(4):
            numerator=sum(x[a,s]*x[b,t]+x[b,s]*x[a,t] for a,b in edges)
            expected[s,t]=30/58*numerator/np.sqrt(sum(x[:,s]**2)*sum(x[:,t]**2))
    assert np.max(abs(c-expected))<1e-12
    cc=np.array([c+rng.normal(0,.01,c.shape) for _ in range(15)]);fraction=np.ones((15,4))*.25;tr=np.arange(12)
    d1=fit_modules(cc,fraction,tr,[f'S{i:02d}' for i in range(4)],'fixture')
    cc[12:]*=-100;fraction[12:]=0;d2=fit_modules(cc,fraction,tr,[f'S{i:02d}' for i in range(4)],'fixture')
    assert np.array_equal(d1['mean_correlation'],d2['mean_correlation']) and d1['module_keys']==d2['module_keys']
    checks.append('spatial_formula_and_heldout_image_exclusion_from_module_learning')
    grid=np.array([(i*4+j,i*4+j+1) for i in range(4) for j in range(3)]+[(i*4+j,(i+1)*4+j) for i in range(3) for j in range(4)])
    a,st=spatial_null(grid,17,'fixture','p',20261018);b,_=spatial_null(grid,17,'fixture','p',20261018)
    assert np.array_equal(a,b) and st['swaps']==10*len(grid) and not st['partial_null']
    clique=np.array([[i,j] for i in range(4) for j in range(i+1,4)])
    a,st=spatial_null(clique,4,'fixture','p',20261018);assert np.array_equal(a,clique) and st['partial_null'] and st['swaps']==0
    checks.append('null_degree_connectivity_determinism_target_and_unswappable_negative_case')
    # Bridges, cycles, isolates and disconnected components: independent graph partition checks.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    mixed=np.vstack([grid,np.array([[16,17],[17,18],[18,19],[19,20],[20,16],[20,21]])])
    for seed in [20261018,20261019,20261020]:
        out,stats=spatial_null(mixed,23,'fixture','mixed',seed)
        assert np.array_equal(np.bincount(out.ravel(),minlength=23),np.bincount(mixed.ravel(),minlength=23))
        labels=[]
        for graph in [mixed,out]:labels.append(connected_components(coo_matrix((np.ones(len(graph)),(graph[:,0],graph[:,1])),shape=(23,23)),directed=False)[1])
        assert np.array_equal(labels[0][:,None]==labels[0],labels[1][:,None]==labels[1])
        assert stats['attempts']<=100*len(mixed)
    checks.append('compiled_null_exact_partition_degree_and_attempt_limits_on_bridges_cycles_and_isolates')
    M=rng.normal(size=(60,12));T=rng.normal(size=(60,9));w=rng.random(60)
    transform,z=fit_branch(M,T,w,'MT')
    split=transform['M']['rank']
    for block in [z[:,:split],z[:,split:]]:assert abs(np.average(np.sum(block*block,axis=1),weights=w)-.5)<1e-12
    assert np.array_equal(z,apply_branch(M,T,transform))
    checks.append('weighted_joint_role_energy_and_identical_frozen_transform')
    # Full role selection fixture exercises unseen states, all three capacities and heldout exclusion.
    fixtures=[]
    for patient in range(13):
        nobs=40;area=rng.uniform(50,200,nobs);group=np.tile([0.,1.],20)
        H=rng.normal(size=(nobs,7))*.1+group[:,None]*3
        UNI=rng.normal(size=(nobs,32))*.1+group[:,None]*3
        G=rng.uniform(.01,.99,(nobs,53));G[:,:7]=rng.normal(size=(nobs,7))*.1+group[:,None]*3
        fixtures.append(dict(patient='fixture'+str(patient),H=H,UNI32=UNI,G=G,
            observation_area_um2=area,window_area_um2=area.copy(),observation_state=np.repeat([0,1],20),observation_window=np.arange(nobs)))
    for mode in ['M','T','MT']:
        model=learn_roles(fixtures,np.arange(12),mode,'role_fixture')
        assert all(m['status']=='unseen_training_state' for m in model['models'][2:])
        assert all(m.get('actual_rank',0)<=8 for m in model['models'])
        assert all(row<12 for m in model['models'] for row,obs in m.get('sampling_keys',[]))
        fractions,keys,labels=assign_roles(fixtures[-1],model)
        assert np.allclose(fractions.sum(1),1) and len(labels)==40 and len(keys)==sum(m['k'] for m in model['models'])
    checks.append('full_M_TOP_MT_role_learning_capacity_unseen_states_training_samples_and_exhaustive_assignment')
    values=np.array([[1,1,np.nan,0],[2,2,3,0],[3,3,np.nan,1],[4,4,np.nan,1],[999,999,999,0]],float)
    pp,zz=pca_fit(dict(values=values,keys=['x','duplicate','sparse','present'],indicator=[False,False,False,True]),np.arange(4))
    assert 'sparse' in pp['deleted_for_support'] and 'duplicate' not in [pp['expanded_keys'][i] for i in pp['expanded_keep']]
    changed=values.copy();changed[4]=-1e9;qq,_=pca_fit(dict(values=changed,keys=['x','duplicate','sparse','present'],indicator=[False,False,False,True]),np.arange(4))
    for k in ['mean','scale','loadings','median']:assert np.array_equal(pp[k],qq[k])
    checks.append('training_support_missing_indicators_duplicates_and_heldout_transform_exclusion')
    from measure import betweenness,topology
    adj=np.array([[0,1,0],[1,0,1],[0,1,0]],bool);assert np.array_equal(betweenness(adj),[0,1,0])
    g=topology(np.array([0]),np.array([0]),np.array([0.]),[])
    assert g[0,0]==g[0,3]==0 and np.isnan(g[0,7:27]).all() and np.isnan(g[0,47:49]).all()
    assert np.array_equal(g[0,49:],[1,1,1,1])
    checks.append('local_graph_betweenness_singleton_no_P_and_no_true_boundary')
    # Independent real sentinel graph recomputation, one fixed populated even-phase window each.
    import sqlite3
    from measure import ParentSupport,build_window,TISSUE
    for patient in ['TCGA-BR-7703','TCGA-3M-AB47','TCGA-CD-8524']:
        raw=undump(ROOT/'features/patients'/patient/'raw.pkl');task=read(TISSUE/'manifests/wsis'/raw['wsi']/'resolved_task.json')
        con=sqlite3.connect('file:'+task['output_dir']+'/graph.sqlite?mode=ro&immutable=1',uri=True);con.row_factory=sqlite3.Row
        query="SELECT DISTINCT w.* FROM windows w JOIN edges e ON w.window_id=e.window_id WHERE w.i%2=0 AND w.j%2=0 AND e.relation='P' ORDER BY w.i,w.j LIMIT 1"
        win=dict(con.execute(query).fetchone());box=tuple(win[k] for k in ['x0','y0','x1','y1']);support=ParentSupport(task);labels,_=support.read_window(box)
        rebuilt=build_window(labels,support.states,box)
        original=[tuple(r) for r in con.execute('SELECT a,b,relation,length_px,distance_sq FROM edges WHERE window_id=? ORDER BY a,b',(win['window_id'],))]
        actual=sorted((q['a'],q['b'],q['relation'],q['length_px'],q['distance_sq']) for q in rebuilt['edges'])
        assert original==actual
        expected_areas={r['region_id']:r['area_px'] for r in con.execute('SELECT region_id,area_px FROM window_nodes WHERE window_id=?',(win['window_id'],))}
        assert expected_areas==rebuilt['nodes'];con.close()
        checks.append('independent_C_P_exact_distance_and_contact_replay:'+patient)
    write(ROOT/'results/scientific_verification.json',dict(status='passed',checks=checks,fixtures_not_production_results=True))
    return checks
