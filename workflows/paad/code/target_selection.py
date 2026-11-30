"""Training-only reservation of one operable primary triangle family.

The existing contribution shortlist supplies the remaining four seats. The
primary is selected before held-out measurements or model responses are used.
The full-patch area bound is sufficient, not necessary, for a legal patch edit.
"""
from collections import Counter
from functools import lru_cache
import itertools
import numpy as np

CONTEXTS = ('PCC', 'PCP', 'PPP', '0CC', '0CP', '0PP')
MIN_PATIENTS = 20
MIN_SITES = 3
TOP_CONTRIBUTION_POOL = 20
FULL_PATCH_PIXELS = 224 * 224
MAX_SOURCE_FRACTION = .025


@lru_cache(maxsize=None)
def exact_key(source, recipient, context):
    colors = (source, source, recipient)
    pairs = ((0, 1), (0, 2), (1, 2))
    edge_map = {'PCC': (2,1,1), 'PCP': (2,1,2), 'PPP': (2,2,2),
                '0CC': (0,1,1), '0CP': (0,1,2), '0PP': (0,2,2)}
    edges = edge_map[context]; values = []
    for p in itertools.permutations(range(3)):
        c = [colors[i] for i in p]
        e = [edges[pairs.index(tuple(sorted((p[i],p[j]))))] for i,j in pairs]
        values.append((c[0]*400+c[1]*20+c[2])*27+e[0]*9+e[1]*3+e[2])
    return 2300000+min(values)


def reserve_primary(compositions, global_scores, eligible, measurements, sources,
                    original_selected, training_ids):
    n = len(training_ids)
    assert n == len(measurements) == len(sources)
    records = []
    for j, composition in enumerate(compositions):
        if not eligible[j] or global_scores[j] <= 1e-12:
            continue
        multiplicities = Counter(composition)
        if sorted(multiplicities.values()) != [1, 2]:
            continue
        source = next(s for s,k in multiplicities.items() if k == 2)
        recipient = next(s for s,k in multiplicities.items() if k == 1)
        keys = [exact_key(source, recipient, c) for c in CONTEXTS]
        counts = np.array([[m['type_counts'].get(k,0) for k in keys] for m in measurements], dtype=np.int64)
        areas = np.array([m['state_area_pixels'] for m in measurements], dtype=np.int64)
        # At this area bound, every original patch (including the PCP role)
        # fits the maximum ceiling. Smaller partial patches can also fit, but
        # are not counted as guaranteed here.
        budget = areas[:, source] >= FULL_PATCH_PIXELS / MAX_SOURCE_FRACTION
        pcp = counts[:, 1] > 0
        operable = pcp & budget
        supported_sites = len({s for s,yes in zip(sources,operable) if yes})
        if operable.sum() < MIN_PATIENTS or supported_sites < MIN_SITES:
            continue
        factors = np.column_stack([
            areas[:,source] / areas.sum(axis=1),
            [m['same_state_P_pair_counts'][source]/m['D_area_mm2'] for m in measurements],
            (counts[:,1]-counts[:,0])/(1+counts.sum(axis=1)),
        ])
        iqr = np.quantile(factors,.75,axis=0)-np.quantile(factors,.25,axis=0)
        scale = np.where(iqr>0,iqr,factors.std(axis=0))
        if not (np.isfinite(scale).all() and (scale>0).all()):
            continue
        records.append(dict(index=j,composition=tuple(composition),source_state=source,recipient_state=recipient,
                            gross_contribution=float(global_scores[j]),training_PCP_loci=int(counts[:,1].sum()),
                            training_PCP_holders=int(pcp.sum()),training_budget_guaranteed_holders=int(operable.sum()),
                            training_budget_guaranteed_TSS=supported_sites,
                            training_all_three_backgrounds=int((operable & (counts[:,0]>0) & (counts[:,2]>0)).sum()),
                            training_factor_scales=scale.tolist()))
    pool = sorted(records,key=lambda r:(-r['gross_contribution'],r['composition']))[:TOP_CONTRIBUTION_POOL]
    ranked = sorted(pool,key=lambda r:(-r['training_budget_guaranteed_holders'],
                                       -r['training_all_three_backgrounds'],
                                       -r['gross_contribution'],r['composition']))
    if not ranked:
        return None,list(original_selected),dict(status='no_training_operable_primary',eligible_candidates=records,pool=[],heldout_used=False)
    chosen = ranked[0]; same = next((dict(c) for c in original_selected if tuple(c['composition'])==chosen['composition']),None)
    entry = same or dict(composition=chosen['composition'])
    if same: entry['original_shortlist_route'] = same['route']
    entry.update(route='PRIMARY_OPERABLE',primary_selection=chosen)
    selected = [entry]+[dict(c) for c in original_selected if tuple(c['composition'])!=chosen['composition']][:4]
    primary = {k:v for k,v in chosen.items() if k!='index'}
    primary['route']='PRIMARY_OPERABLE'
    return primary,selected,dict(status='available',eligible_candidates=records,pool=pool,
                                chosen=chosen,heldout_used=False,selection_uses_prediction_responses=False,
                                ranking='top20_training_gross_then_budget_guaranteed_patient_coverage_then_three_background_coverage_then_gross_then_canonical',
                                minimum_training_patients=MIN_PATIENTS,minimum_training_TSS=MIN_SITES,
                                full_patch_pixels=FULL_PATCH_PIXELS,maximum_source_fraction=MAX_SOURCE_FRACTION)
