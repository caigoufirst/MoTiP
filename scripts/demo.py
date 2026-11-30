#!/usr/bin/env python3
"""Small synthetic MoTiP example using the frozen graph-edit implementation.

This example constructs synthetic tissue support, performs an actual relation
override, remeasures all graph features, and accounts for a fixed illustrative
linear score. It is not a patient result or a trained prognostic model.
"""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT/'workflows/paad/code'))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix='motip-demo-'))
    if args.output: out.mkdir(parents=True, exist_ok=False)
    (out/'environment').mkdir(exist_ok=True)
    import numpy as np
    import pandas as pd
    from graphs import Support, native
    from operators import auxiliary, plan, same_instance, execute
    from modeling import triangle_family
    from algorithms.graph_primitives import feature_hash
    from algorithms.decoder_primitives import recover

    config = dict(work_root=str(out))
    native(config)
    xy = np.array([(r,c) for r in range(3) for c in range(3)])
    masks = np.ones((9,224,224),bool)
    frame = pd.DataFrame(dict(patch_id=[f'synthetic_{i}' for i in range(9)],
        global_grid_row=xy[:,0], global_grid_column=xy[:,1], effective_support_pixels=masks.sum((1,2))))
    source = Support('SYNTHETIC', frame, lambda i:masks[i])
    source.primitives()
    labels = np.array([0,1,0,1,0,1,0,1,0],np.int32)
    base = source.rebuild(labels,'original')
    base.base_features.update(**auxiliary(base))
    base.input_hash = feature_hash(base.base_features)
    distances = np.full((9,20),100.)
    distances[np.arange(9),labels] = 0
    runner = 1-labels
    distances[np.arange(9),runner] = 2
    protocol = json.loads((ROOT/'protocols/paad/SHARED_PROTOCOL.json').read_text())
    primary = dict(source_state=0,recipient_state=1,composition=(0,0,1))
    design = plan(base,runner,distances,primary,protocol,'synthetic_slide')
    context = same_instance(design,base,primary,'synthetic_slide')
    if context['status'] != 'available':
        raise RuntimeError('Synthetic four-state fixture is unavailable')
    measured = {}
    receipts = {}
    for corner,state_id in context['states'].items():
        measured[corner], receipts[corner] = execute(base,design['states'][state_id])
    # Fixed synthetic coefficients and a union feature schema, not fitted on responses.
    keys = sorted(set().union(*(g.base_features['type_counts'] for g in measured.values())))
    beta = np.array([(.03 if i%2 else -.02) for i in range(len(keys))])
    target_keys = {key for _,key in triangle_family((0,0,1),True)}
    target = np.array([key in target_keys for key in keys])
    inputs = {corner:np.log1p([g.base_features['type_counts'].get(k,0) for k in keys]) for corner,g in measured.items()}
    scores = {corner:float(z@beta) for corner,z in inputs.items()}
    contrasts = {}
    for corner in ('10','01','11'):
        contribution = beta*(inputs[corner]-inputs['00'])
        delta = scores[corner]-scores['00']
        assert np.isclose(contribution.sum(),delta,atol=1e-12)
        contrasts[corner] = dict(target_motif_contribution=float(contribution[target].sum()),
            other_input_contribution=float(contribution[~target].sum()), total_score_change=delta,
            accounting_error=float(contribution.sum()-delta),
            changed_feature_coordinates=int(np.count_nonzero(inputs[corner]-inputs['00'])),
            restored_original_graph=receipts[corner]['real_restore'])
    X = np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1]],float)
    known = np.array([.4,-.2,.7])
    decoded = recover(X,(X@known)[:,None])
    assert np.allclose(decoded['beta'][:,0],known)
    report = dict(scope='Synthetic demonstration only; no clinical data, image encoding or cohort training',
        graph=dict(patches=9,regions=int(base.np),original_motif_instances=len(base.base_loci)),
        four_state_design=context['expected_contexts'],
        operations=dict(X='same-source proximity relation P to 0',Z='one contact relation C to P'),
        predictor='Illustrative fixed linear score on log1p motif counts; not a paper model',
        accounting=contrasts,
        same_instance_interaction=scores['11']-scores['10']-scores['01']+scores['00'],
        known_rule_recovery=dict(coefficients=known.tolist(),recovered=decoded['beta'][:,0].tolist()),
        all_restorations_passed=all(r['passed'] for r in receipts.values()),
        note='The full stored model-input vector is remeasured by the graph engine. This small score reads motif-count coordinates only; use the full-cohort accounting modules for all fitted input blocks.')
    (out/'DEMO_RESULT.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['Synthetic MoTiP demonstration','',f"Graph: 9 synthetic patches; {base.np} regions.",
           'Four states preserve the original instance while changing X and Z.',
           'Every edited state is actually restored and checked against the original graph.','',
           'State | Target contribution | Other contribution | Total score change']
    for corner,r in contrasts.items():
        lines.append(f"{corner} | {r['target_motif_contribution']:+.6f} | {r['other_input_contribution']:+.6f} | {r['total_score_change']:+.6f}")
    lines += ['', 'These numbers illustrate the calculation; they are not experimental findings.']
    (out/'DEMO_README.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines)); print(f'\nSaved: {out}')

if __name__=='__main__':
    main()
