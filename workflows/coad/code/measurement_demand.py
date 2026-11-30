"""Execution demand derived solely from frozen fitting/validation populations.

No outcome value, test coverage, response, score, or candidate ranking is used.
The scientific scope tree is unchanged; this is a union of its consumers.
"""
from collections import defaultdict
from local_method.runtime import object_sha


def from_blueprint(bp):
    ids = tuple(bp['patient_ids'])
    procedures = {p['procedure_id']: p for p in bp['procedures']}
    scopes = {s['scope_id']: s for s in bp['training_scopes']}
    demand = defaultdict(set)
    reasons = defaultdict(set)

    def add(training, needed, reason):
        key = object_sha(sorted(ids[int(i)] for i in training))
        if key not in scopes:
            raise ValueError('Consumer refers to an unregistered training set')
        demand[key].update(map(int, needed))
        reasons[key].add(reason)

    for scope in scopes.values():
        add(scope['training_rows'], scope['training_rows'], 'fit_training_rows')
        for use in scope['uses']:
            if '/CT_generator_' not in use:
                continue
            parts = use.split('/')
            p = procedures[parts[1]]
            parent = p['training_rows'] if parts[2] == 'full' else p['inner'][int(parts[2].split('_')[1])]['train']
            add(scope['training_rows'], parent, use)
    for p in procedures.values():
        for i, q in enumerate(p['inner']):
            add(q['train'], p['training_rows'], 'candidate_validation/' + p['procedure_id'] + '/' + str(i))
    for c in bp['crossfits']:
        parent = procedures[c['procedure_id']]
        for child in c['crossfit_procedure_ids']:
            add(procedures[child]['training_rows'], parent['training_rows'], 'selected_crossfit/' + c['procedure_id'])
    for outer in bp['outer']:
        add(outer['train'], set(outer['train']) | set(outer['test']), 'outer_prediction/' + str(outer['fold']))
        for child in outer['motif_inner_procedure_ids']:
            add(procedures[child]['training_rows'], outer['train'], 'motif_validation/' + str(outer['fold']))
    if set(demand) != set(scopes):
        raise AssertionError('Incomplete registered scope coverage')
    rows = []
    for key in sorted(scopes):
        s = scopes[key]
        needed = sorted(demand[key])
        if not set(s['training_rows']) <= set(needed) or not set(needed) <= set(range(len(ids))):
            raise AssertionError('Invalid demanded population')
        rows.append(dict(scope_id=key, training_rows=list(s['training_rows']),
                         training_patient_ids=list(s['training_patient_ids']),
                         measurement_rows=needed, measurement_patient_ids=[ids[i] for i in needed],
                         reasons=sorted(reasons[key])))
    return dict(patient_ids=list(ids), scopes=rows, required_scope_patient_tasks=sum(len(r['measurement_rows']) for r in rows),
                training_sets_unchanged=True, outcomes_or_test_responses_used=False)


class DemandPlan:
    def __init__(self, manifest):
        self.manifest = manifest
        self.patient_ids = tuple(manifest['patient_ids'])
        self.scopes = {s['scope_id']: s for s in manifest['scopes']}
        self.by_rows = {tuple(sorted(s['training_rows'])): s for s in manifest['scopes']}
        self.identity = object_sha(manifest)
        if len(self.by_rows) != len(self.scopes):
            raise ValueError('Duplicate training sets in demand manifest')

    def entry(self, tr):
        key = tuple(sorted(map(int, tr)))
        if len(set(key)) != len(key) or key not in self.by_rows:
            raise ValueError('Unregistered execution demand')
        return self.by_rows[key]

    def rows(self, tr):
        return tuple(self.entry(tr)['measurement_rows'])

    def require(self, tr, rows):
        missing = set(map(int, rows)) - set(self.rows(tr))
        if missing:
            raise ValueError('Unmeasured rows requested: ' + repr(sorted(missing)))
