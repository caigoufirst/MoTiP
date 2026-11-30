"""Independent critical counts and frozen forward, without training transforms."""
from collections import Counter,defaultdict
import itertools,math
import numpy as np

def six_counts(graph,source,recipient):
    observations=defaultdict(set)
    for w in range(graph.coarse_nw):
        nodes=graph.nodes[w];matrix=graph.matrices[w];ss=[i for i,p in enumerate(nodes) if graph.states[p]==source];tt=[i for i,p in enumerate(nodes) if graph.states[p]==recipient]
        for a,b in itertools.combinations(ss,2):
            same=int(matrix[a,b])
            if same not in [0,2]:continue
            for z in tt:
                other=sorted([int(matrix[a,z]),int(matrix[b,z])])
                if other not in [[1,1],[1,2],[2,2]]:continue
                context=('P' if same==2 else '0')+{(1,1):'CC',(1,2):'CP',(2,2):'PP'}[tuple(other)]
                # Keep distinct physical edge maps even when the canonical type
                # is identical (the C and P endpoints may exchange roles).
                key=(int(nodes[a]),int(nodes[b]),int(nodes[z]),same,int(matrix[a,z]),int(matrix[b,z]),context)
                observations[key].add((graph.windows[w]['i'],graph.windows[w]['j']))
    counts=Counter()
    for key,coords in observations.items():
        left=set(coords)
        while left:
            todo=[min(left)];left.remove(todo[0]);counts[key[-1]]+=1
            while todo:
                i,j=todo.pop()
                for p in [(i+1,j),(i-1,j),(i,j+1),(i,j-1)]:
                    if p in left:left.remove(p);todo.append(p)
    return dict(counts)

def ap_decode(key):
    key=int(key);n=key>>60;edge_bits=n*(n-1);color=(key&((1<<60)-1))>>edge_bits;edge=key&((1<<edge_bits)-1)
    states=[(color>>(5*(n-1-i)))&31 for i in range(n)];matrix=np.zeros((n,n),np.uint8)
    for a,b in reversed(list(itertools.combinations(range(n),2))):matrix[a,b]=matrix[b,a]=edge&3;edge>>=2
    return states,matrix

def ap_counts(graph,keys):
    """Count represented AP coordinates by color-preserving graph isomorphism."""
    targets={int(k):ap_decode(k) for k in keys};out=Counter()
    for w in sorted(graph.ap_window_set):
        nodes=graph.nodes[w];states=graph.states[nodes];rr=graph.matrices[w];positions={int(s):np.flatnonzero(states==s).tolist() for s in np.unique(states)}
        for key,(target,matrix) in targets.items():
            counts=Counter(target)
            if any(len(positions.get(s,[]))<n for s,n in counts.items()):continue
            colors=sorted(counts);subsets=[list(itertools.combinations(positions[s],counts[s])) for s in colors]
            for grouped in itertools.product(*subsets):
                # Distinct physical node set counted once despite automorphisms.
                orders=[list(itertools.permutations(v)) for v in grouped];found=False
                for permutation in itertools.product(*orders):
                    ns=tuple(i for group in permutation for i in group)
                    assert [int(states[i]) for i in ns]==target
                    if np.array_equal(rr[np.ix_(ns,ns)],matrix):found=True;break
                if found:out[key]+=1
    return {int(k):int(out[k]) for k in keys}

def check_counts(graph,primary,ap_keys=()):
    from discovery import context_type
    checks={}
    if primary:
        source=primary['source_state'];recipient=primary['recipient_state'];independent=six_counts(graph,source,recipient);reported=Counter()
        for key,value in graph.base_features['type_counts'].items():
            context=context_type(key,source,recipient)
            if context:reported[context]+=value
        assert Counter(independent)==reported,(independent,reported)
        checks['all_registered_six_type_locus_counts_exact']=True
    if ap_keys:
        count=ap_counts(graph,ap_keys);expected={int(k):graph.base_features['AP_all_counts'].get(int(k),0) for k in ap_keys}
        assert count==expected,(count,expected);checks['represented_AP_counts_exact']=True
    return checks

def _log_baseline(baseline,tau=730.):
    index=int(np.searchsorted(baseline.unique_times_,tau,side='right'))-1
    if index<0:return -np.inf
    return float(baseline.log_cumulative_hazard_[index])

def forward(model,measurement,clinical):
    """Direct scalar formulas; no calls to modeling/training forward functions."""
    back=model['backbone'];tissue=back['tissue'];cursor=0;tissue_eta=0.;raw_banks={}
    from graphs import schema
    ds=schema()
    for state,kept in zip(tissue['states'],tissue['keeps']):
        ids=state['ids']
        if state['kind']=='area':
            numerator=measurement['area'][ids];denominator=measurement['den'][ds.cg[ids]]
            proportions=state['prior'].copy();hit=denominator>0;proportions[hit]=numerator[hit]/denominator[hit];raw=np.sqrt(proportions)
        else:raw=np.concatenate([measurement['coverage'][ids],measurement['concentration'][ids],measurement['valid'],measurement['empty']])
        standardized=(raw[state['positions']]-state['mean'])/state['scale'];scores=[]
        for block in state['blocks']:
            for j in range(block['loadings'].shape[1]):scores.append(math.fsum(standardized[block['positions']]*block['loadings'][:,j]))
        value=np.asarray(scores)[kept];weights=tissue['coef'][cursor:cursor+len(kept)];cursor+=len(kept)
        tissue_eta+=math.fsum(value*weights);raw_banks[state['kind']]=raw
    if back['kind']=='CT':
        clinical_model=back['clinical'];st=clinical_model['state']
        try:age=float(clinical['Age'])
        except (ValueError,TypeError):age=np.nan
        missing=not math.isfinite(age);age=st['age_median'] if missing else age
        sex=str(clinical['Gender']).upper();stage=str(clinical['Stage']);sex=sex if sex in st['gender_levels'] else 'unknown';stage=stage if stage in st['stage_levels'] else 'unknown'
        raw=np.array([age,missing,*[sex==v for v in st['gender_levels'][1:]],*[stage==v for v in st['stage_levels'][1:]]],float)
        clinical_eta=math.fsum(((raw[st['keep']]-st['mean'])/st['scale'])*clinical_model['coef'])
        score=_log_baseline(tissue['baseline'])+tissue_eta
        eta=_log_baseline(clinical_model['baseline'])+clinical_eta+(score-back['generator_mean'])/back['generator_scale']*back['coef'][0]
    else:eta=tissue_eta
    st=model['state'];raw=np.zeros(st['raw_dimension']);D=measurement['D_area_mm2'];nAP=len(st['ap_keys'])
    for j,key in enumerate(st['ap_keys']):
        count=measurement['AP_all_counts'].get(int(key),0);opportunities=measurement['opportunities'][(int(key)>>60)-4]
        raw[j]=math.log1p(count/D);raw[nAP+j]=math.sqrt(count/opportunities) if opportunities else 0.
    for group in st['groups']:
        count=np.array([measurement['type_counts'].get(int(k),0) for k in group['numeric_keys']],float);total=math.fsum(count);A=math.log1p(total/D)
        fraction=count/total if total else group['pi'];raw[group['a_col']]=A
        raw[group['x_cols']]=[A*math.fsum((fraction-group['pi'])*group['H'][:,j]) for j in range(len(group['x_cols']))]
    standardized=(raw[st['keep']]-st['mean'])/st['scale'];standardized[st['zero_design_positions']]=0.
    eta+=math.fsum(standardized*model['coef']);logH=eta+_log_baseline(model['baseline'])
    supported=model['baseline'].unique_times_[-1]>=730 and np.isfinite(_log_baseline(model['baseline']))
    risk=(-math.expm1(-math.exp(logH)) if logH<math.log(np.finfo(float).max) else 1.) if supported else np.nan
    return dict(eta=float(eta),risk730=risk,AP_raw=raw,banks=raw_banks)
