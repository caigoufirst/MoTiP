"""Fixed post-hoc diagnosis. Read existing selected predictions; never fit a model."""
from runtime import *
pin(32)
protect()
OUT = DATA_ROOT / 'diagnosis_20261009'
CODE = ROOT / 'audit/diagnosis_20261009'
OUT.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(OUT / 'mplconfig')

# This process can write only its new diagnostic products (or transient /tmp).
def output_guard(event, args):
    paths = []
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            paths = args[:1]
    elif event in ('os.mkdir', 'os.remove', 'os.rmdir', 'os.rename', 'os.symlink'):
        paths = args[:2] if event == 'os.rename' else args[:1]
    for p in paths:
        if isinstance(p, (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(p)).resolve()
            if event == 'os.mkdir' and p.is_dir():
                continue
            if not any(p.is_relative_to(q) for q in (OUT, Path('/tmp'), Path('/dev'))):
                raise PermissionError('Diagnostic read-only boundary: ' + str(p))
sys.addaudithook(output_guard)

f = legacy()
e, np, pd = f.e, f.e.np, f.e.pd
from scipy.stats import rankdata
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from threadpoolctl import threadpool_info

# Fail closed if any fitting API is accidentally called during this diagnosis.
def prohibit_fit(*args, **kwargs):
    raise RuntimeError('Model fitting is prohibited in this diagnostic run')
e.RidgeCox.fit = prohibit_fit
FIT_CALLS = []
def fit_guard(frame, event, arg):
    if event == 'call' and frame.f_code.co_name in ('fit', 'fit_transform', 'partial_fit', 'pca_fit', 'fit_node', 'fit_original'):
        FIT_CALLS.append([frame.f_code.co_filename, frame.f_code.co_name])
        raise RuntimeError('Unexpected fitting call: ' + str(FIT_CALLS[-1]))
sys.setprofile(fit_guard)

INPUTS = {}
CHECKS = Counter()
MAX_ERROR = Counter()

def track(p):
    p = Path(p).resolve()
    if str(p) not in INPUTS:
        INPUTS[str(p)] = identity(p)
    return p

def jread(p):
    return read(track(p))

def pload(p):
    return undump(track(p))

def tsv(p):
    return pd.read_csv(track(p), sep='\t')

def close(a, b, name, atol=1e-10):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (name, a.shape, b.shape)
    assert np.allclose(a, b, atol=atol, rtol=0, equal_nan=True), name
    good = np.isfinite(a) & np.isfinite(b)
    if good.any():
        MAX_ERROR[name] = max(MAX_ERROR[name], float(np.max(abs(a[good] - b[good]))))
    CHECKS[name] += 1

def corr(x, y, rank=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return np.nan
    if rank:
        x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])

def ratio(a, b):
    return float(a / b) if b > 0 else np.nan

def save(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT / (name + '.tsv'), sep='\t', index=False)
    return df

def stamp(event, **values):
    print(json.dumps(clean(dict(event=event, utc=datetime.now(timezone.utc).isoformat(), **values)), ensure_ascii=False), flush=True)

def main():
    start = time.time()
    import psutil
    assert shutil.disk_usage(DATA_ROOT).free >= 75 * 1024**3
    assert psutil.virtual_memory().available > 32 * 1024**3
    assert os.sched_getaffinity(0) == {32}
    assert all(p['num_threads'] == 1 for p in threadpool_info())
    assert jread(ROOT / 'results/final_integrity_verification.json')['status'] == 'passed'
    critical = [ROOT / q for q in [
        'protocol/diagnosis_20261009.md', 'protocol/training_source_binding.json',
        'protocol/v16_pure_tissue_ecology_20261008.models.tsv', 'inputs/cohort.tsv',
        'results/measurement_coverage.tsv', 'results/cumulative_cindex.tsv',
        'results/performance.tsv', 'results/repeat_cindex.tsv', 'results/paired_deltas.tsv',
        'predictions/OOF_predictions.parquet', 'FINAL_STATUS.json']]
    hashes = {str(track(p)): sha(p) for p in critical}
    # Snapshot all existing small scientific source/report/protocol files as well.
    for parent in ('source', 'results', 'protocol', 'inputs'):
        for p in (ROOT / parent).rglob('*'):
            if p.is_file() and not p.resolve().is_relative_to(OUT):
                track(p)
    write(OUT / 'run_registration.json', dict(
        status='registered_before_diagnostic_computation', utc=datetime.now(timezone.utc).isoformat(),
        protocol=str(ROOT / 'protocol/diagnosis_20261009.md'), protocol_sha256=sha(critical[0]),
        code_sha256=sha(CODE / 'diagnose.py'), input_sha256=hashes,
        post_hoc=True, new_model_fits_permitted=False, PT4_started=False,
        cores=[32], library_threads=1, GPU=0, THP_disabled=True))
    d = e.load_data()
    cohort = tsv(ROOT / 'inputs/cohort.tsv').sort_values('row_index')
    assert len(d.y) == 345 and int(d.y['event'].sum()) == 134
    assert np.array_equal(cohort.patient_id, d.patients.index)
    close(cohort.time, d.y['time'], 'cohort_time', atol=0)
    assert np.array_equal(cohort.event.astype(bool), d.y['event'])
    reg = tsv(ROOT / 'protocol/v16_pure_tissue_ecology_20261008.models.tsv').fillna('')
    manifest = reg.set_index('model_id').to_dict('index')
    assert len(reg) == 89 and int((reg.role == 'new_procedure').sum()) == 84
    refs = {m: ('M0_REG_ON' if q['branch'] == 'T' else 'M1_AREA_LOCAL_ON') for m, q in manifest.items()}
    pred = pd.read_parquet(track(ROOT / 'predictions/OOF_predictions.parquet'))
    assert pred.shape[0] == 184230 and set(pred.model) == set(manifest)
    frames = {(ev, int(rep), m): q.sort_values('row_index').reset_index(drop=True)
              for (ev, rep, m), q in pred.groupby(['evaluation', 'repeat', 'model'], sort=False)}
    n = len(d.y)
    cov = tsv(ROOT / 'results/measurement_coverage.tsv').set_index('patient').loc[d.patients.index].copy()
    assert len(cov) == n and np.isfinite(cov.to_numpy()).all()
    group_masks = [('source_id', str(s), np.asarray(d.sites) == s) for s in sorted(set(d.sites))]
    bins = []
    patient_groups = pd.DataFrame(dict(patient_id=d.patients.index, source_id=d.sites, row_index=np.arange(n)))
    for field in ['D_area_mm2', 'windows', 'coverage_q50']:
        x = cov[field].to_numpy()
        cuts = np.quantile(x, [.25, .5, .75])
        group = np.searchsorted(cuts, x, side='left') + 1
        patient_groups[field] = x
        patient_groups[field + '_quartile'] = group
        bins.append(dict(field=field, cuts=cuts.tolist(), equality_rule='lower_group', construction='equal_patient_outcome_blind'))
        group_masks.extend((field, 'Q' + str(k), group == k) for k in range(1, 5))
    save('patient_coverage_groups', patient_groups)
    write(OUT / 'coverage_bins.json', bins)
    same_source = np.asarray(d.sites)[:, None] == np.asarray(d.sites)[None, :]
    old_repeat = tsv(ROOT / 'results/repeat_cindex.tsv').set_index(['evaluation', 'repeat', 'model'])
    group_rows, pair_rows, repeat_rows, fold_rows, risk_rows = [], [], [], [], []
    fold_metrics = {}
    for ev in ['development', 'source']:
        for rep in (range(5) if ev == 'development' else [0]):
            reference_matrices = {}
            for reference in ['M0_REG_ON', 'M1_AREA_LOCAL_ON']:
                q = frames[ev, rep, reference]
                reference_matrices[reference] = e.original.base.pair_matrices(d.y, q.risk_tau.to_numpy(), q.Uno_event_weight.to_numpy())
            for model in manifest:
                q = frames[ev, rep, model]
                assert np.array_equal(q.row_index, np.arange(n)) and np.array_equal(q.patient_id, d.patients.index)
                assert np.array_equal(q.source_id, d.sites) and q.fold.nunique() == 5
                reference = refs[model]
                r = frames[ev, rep, reference]
                close(q.Uno_event_weight, r.Uno_event_weight, 'shared_frozen_IPCW', atol=0)
                a, b = e.original.base.pair_matrices(d.y, q.risk_tau.to_numpy(), q.Uno_event_weight.to_numpy())
                ar, br = reference_matrices[reference]
                assert np.array_equal(b, br)
                delta_a, den = a - ar, float(b.sum())
                brier = q[[f'brier_{j}' for j in range(12)]].to_numpy()
                rbrier = r[[f'brier_{j}' for j in range(12)]].to_numpy()
                assert np.isfinite(brier).all() and np.isfinite(rbrier).all()
                ibs = np.trapezoid(brier, d.grid, axis=1) / (d.grid[-1] - d.grid[0])
                ribs = np.trapezoid(rbrier, d.grid, axis=1) / (d.grid[-1] - d.grid[0])
                C, B, I = a.sum() / den, brier[:, -1].mean(), ibs.mean()
                old = old_repeat.loc[ev, rep, model]
                close([C, B, I], [old.C, old.Brier_730, old.IBS], 'original_primary_metrics_reproduced', atol=1e-12)
                key = dict(evaluation=ev, repeat=rep, model=model, reference=reference)
                repeat_rows.append(dict(**key, C=C, Brier_730=B, IBS=I, delta_C=delta_a.sum()/den,
                    delta_Brier_730=np.mean(brier[:, -1]-rbrier[:, -1]), delta_IBS=np.mean(ibs-ribs)))
                risk_rows.append(dict(**key, Spearman=corr(q.risk_tau, r.risk_tau, True), Pearson=corr(q.risk_tau, r.risk_tau)))
                for fold in range(5):
                    ix = np.flatnonzero(q.fold.to_numpy() == fold)
                    qa, qb = a[np.ix_(ix, ix)], b[np.ix_(ix, ix)]
                    values = dict(C=ratio(qa.sum(), qb.sum()), Brier_730=brier[ix, -1].mean(), IBS=ibs[ix].mean(),
                                  patients=len(ix), events=int(d.y['event'][ix].sum()), comparable_weight=float(qb.sum()))
                    fold_metrics[ev, rep, fold, model] = values
                    fold_rows.append(dict(**key, fold=fold, **values))
                grouped_contributions = Counter()
                for dim, group, mask in group_masks:
                    ix = np.flatnonzero(mask)
                    den_within = b[np.ix_(ix, ix)].sum()
                    contribution = delta_a[mask, :].sum() / den
                    grouped_contributions[dim] += contribution
                    group_rows.append(dict(**key, dimension=dim, group=group, patients=int(mask.sum()),
                        events=int(d.y['event'][mask].sum()), events_before_730=int((d.y['event'][mask] & (d.y['time'][mask] < 730)).sum()),
                        C_within_group=ratio(a[np.ix_(ix, ix)].sum(), den_within),
                        reference_C_within_group=ratio(ar[np.ix_(ix, ix)].sum(), den_within),
                        within_group_comparable_weight=den_within, event_origin_comparable_weight=b[mask, :].sum(),
                        event_origin_pair_fraction=b[mask, :].sum()/den, pooled_delta_C_contribution=contribution,
                        Brier_730=brier[mask, -1].mean(), reference_Brier_730=rbrier[mask, -1].mean(),
                        delta_Brier_730=np.mean(brier[mask, -1]-rbrier[mask, -1]), IBS=ibs[mask].mean(),
                        reference_IBS=ribs[mask].mean(), delta_IBS=np.mean(ibs[mask]-ribs[mask])))
                for dim, total in grouped_contributions.items():
                    close(total, delta_a.sum()/den, 'group_contributions_add_to_pooled_delta_C', atol=1e-12)
                contributions = []
                for label, mask in [('within_TSS', same_source), ('cross_TSS', ~same_source)]:
                    contribution = delta_a[mask].sum() / den
                    contributions.append(contribution)
                    pair_rows.append(dict(**key, pair_type=label, comparable_weight=b[mask].sum(),
                        pair_weight_fraction=b[mask].sum()/den, C=ratio(a[mask].sum(), b[mask].sum()),
                        reference_C=ratio(ar[mask].sum(), b[mask].sum()), pooled_delta_C_contribution=contribution))
                close(sum(contributions), delta_a.sum()/den, 'within_cross_source_add_to_pooled_delta_C', atol=1e-12)
            stamp('OOF_metrics_and_groups_complete', evaluation=ev, repeat=rep)
    repeats = save('recomputed_repeat_metrics', repeat_rows)
    save('outer_fold_metrics', fold_rows)
    save('OOF_risk_correlations', risk_rows)
    grouped = save('group_errors_by_repeat', group_rows)
    pairs = save('source_pair_decomposition_by_repeat', pair_rows)
    def aggregate(frame, keys):
        cols = [c for c in frame.select_dtypes(include=np.number).columns if c != 'repeat']
        out = frame.groupby(keys, sort=False, dropna=False)[cols].agg(lambda x: float(np.mean(x.to_numpy())))
        out['complete_repeats'] = frame.groupby(keys, sort=False, dropna=False).size()
        return out.reset_index()
    save('group_errors', aggregate(grouped, ['evaluation', 'model', 'reference', 'dimension', 'group']))
    save('source_pair_decomposition', aggregate(pairs, ['evaluation', 'model', 'reference', 'pair_type']))

    # Reconstruct selected generator crossfits exactly once per outer scope/block.
    @lru_cache(maxsize=None)
    def generator_info(slot, scope, block):
        spec = d.splits[slot]
        tr, te = np.asarray(spec['train']), np.asarray(spec['test'])
        p = ROOT / 'models/generators' / scope / block
        selected = jread(p / 'selection.json')
        assert selected['complete_algorithm_selection'] and np.array_equal(selected['training_rows'], tr)
        assert len(selected['scores']) == 6
        lam = selected['choice']['candidate']
        raw = pload(p / (str(float(lam)) + '.pkl'))
        assert np.array_equal(raw['training_rows'], tr) and np.array_equal(raw['training_y'], d.y[tr])
        state = raw['state']
        assert np.array_equal(state['training_rows'], tr)
        # Child scope IDs are supplied separately by the already saved fusion.
        return dict(selected=selected, train=tr, test=te, full_logH=raw['all_logH'][te],
            full_risk=1-raw['all_survival'][te, -1], rank=int(state['rank']),
            raw_columns=len(state['raw_keys']), supported_value_columns=len(state['raw_value_ids']),
            missing_indicator_columns=len(state['raw_missing_indicator_ids']), retained_columns=len(state['expanded_keep']),
            support_deleted_columns=len(state['deleted_for_support']),
            support_min=float(np.min(state['measurable_fraction'])), support_median=float(np.median(state['measurable_fraction'])),
            degenerate=raw['degenerate'], measurement_only=raw['measurement_only'], selected_lambda=lam,
            generator_inner_C=selected['choice']['means'][lam])

    verified_generators = {}
    backbone_scopes = {}
    base_train_vectors = {}
    block_rows, interblock_rows, selection_rows, coefficient_rows = [], [], [], []
    unique_blocks, unique_pairs = set(), set()
    procedures = sorted((ROOT / 'models/procedures').rglob('selection.json'))
    assert len(procedures) == 1260
    for pno, path in enumerate(procedures):
        selection = jread(path)
        slot = selection['slot']
        spec = d.splits[slot]
        ev, rep, fold = spec['evaluation'], int(spec['repeat']), int(spec['fold'])
        tr, te = np.asarray(spec['train']), np.asarray(spec['test'])
        assert np.array_equal(selection['training_rows'], tr) and np.array_equal(selection['validation_rows'], te)
        assert set(tr).isdisjoint(te) and len(set(tr) | set(te)) == n
        if ev == 'source':
            assert set(d.sites[tr]).isdisjoint(d.sites[te])
        cached = pload(selection['models'])
        branch = cached['kind']
        reference = {'T': 'M0_REG_ON', 'CT': 'M1_AREA_LOCAL_ON'}[branch]
        scope = selection['scope']
        assert cached['OFF_exact'] and np.array_equal(cached['training_y'], d.y[tr])
        assert np.array_equal(cached['training_rows'], tr) and np.array_equal(cached['validation_rows'], te)
        base_frame = frames[ev, rep, reference].iloc[te]
        close(cached['survival']['OFF'], base_frame[[f'survival_{j}' for j in range(12)]], 'cached_OFF_exact', atol=1e-12)
        active = [g for g in cached['generators'] if not g['degenerate']]
        xt = np.column_stack([g['train'] for g in active]) if active else np.empty((len(tr), 0))
        xv = np.column_stack([g['validation'] for g in active]) if active else np.empty((len(te), 0))
        baseline_train = None
        for lam, fit in cached['fits'].items():
            if fit.get('model') is not None:
                recovered = fit['training_eta'] - xt @ fit['model'].coef_
                if baseline_train is None:
                    baseline_train = recovered
                else:
                    close(recovered, baseline_train, 'baseline_OOF_algebra_across_penalties', atol=1e-12)
        base_key = (slot, branch)
        if baseline_train is not None:
            if base_key in base_train_vectors:
                close(baseline_train, base_train_vectors[base_key], 'baseline_OOF_consistent_across_procedures', atol=1e-12)
            else:
                base_train_vectors[base_key] = baseline_train
        for key in [cached['backbone_scope'], *cached['backbone_crossfit_scopes']]:
            if key not in backbone_scopes:
                backbone_scopes[key] = jread(ROOT / 'models/backbones' / key / 'selection.json')
        parent = backbone_scopes[cached['backbone_scope']]
        assert np.array_equal(parent['training_rows'], tr)
        for i, key in enumerate(cached['backbone_crossfit_scopes']):
            child = backbone_scopes[key]
            inner = spec['inner'][i]
            assert np.array_equal(child['training_rows'], inner['train'])
            assert np.array_equal(child['validation_rows'], inner['validation'])
            assert (set(child['training_rows']) | set(child['validation_rows'])).isdisjoint(te)
        pos = {int(r): i for i, r in enumerate(tr)}
        for g in cached['generators']:
            block = g['block']
            gkey = (slot, scope, block)
            info = generator_info(*gkey)
            if gkey not in verified_generators:
                logh = np.full(len(tr), np.nan)
                for i, child in enumerate(g['child_selections']):
                    inner = spec['inner'][i]
                    ctr, cv = np.asarray(inner['train']), np.asarray(inner['validation'])
                    cp = ROOT / 'models/generators' / child['scope'] / block
                    cs = jread(cp / 'selection.json')
                    assert cs['complete_algorithm_selection'] and len(cs['scores']) == 6
                    assert np.array_equal(cs['training_rows'], ctr) and set(ctr).isdisjoint(cv)
                    assert (set(ctr) | set(cv)) == set(tr) and set(tr).isdisjoint(te)
                    if ev == 'source':
                        assert set(d.sites[ctr]).isdisjoint(d.sites[cv])
                    assert cs['choice'] == child['choice']
                    cr = pload(cp / (str(float(cs['choice']['candidate'])) + '.pkl'))
                    assert np.array_equal(cr['training_rows'], ctr) and np.array_equal(cr['training_y'], d.y[ctr])
                    assert np.array_equal(cr['state']['training_rows'], ctr)
                    logh[[pos[int(r)] for r in cv]] = cr['all_logH'][cv]
                assert np.isfinite(logh).all()
                close(logh.mean(), g['mean'], 'generator_crossfit_mean', atol=1e-12)
                close(logh.std(), g['scale'], 'generator_crossfit_sd', atol=1e-12)
                z = np.zeros(len(tr)) if g['degenerate'] else (logh-g['mean'])/g['scale']
                v = np.zeros(len(te)) if g['degenerate'] else (info['full_logH']-g['mean'])/g['scale']
                close(z, g['train'], 'legal_generator_train_OOF_reconstruction', atol=1e-12)
                close(v, g['validation'], 'legal_generator_outer_reconstruction', atol=1e-12)
                verified_generators[gkey] = (z, v)
            else:
                z, v = verified_generators[gkey]
                close(z, g['train'], 'shared_generator_train_OOF_identity', atol=1e-12)
                close(v, g['validation'], 'shared_generator_outer_identity', atol=1e-12)
            unique = (slot, branch, block)
            if unique not in unique_blocks:
                unique_blocks.add(unique)
                aa, bb = e.original.base.pair_matrices(d.y[te], info['full_risk'], base_frame.Uno_event_weight.to_numpy())
                descriptive = {k: v for k, v in info.items() if k not in ('selected', 'train', 'test', 'full_logH', 'full_risk')}
                block_rows.append(dict(slot=slot, evaluation=ev, repeat=rep, fold=fold, branch=branch, block=block,
                    **descriptive, native_indicator_block=(block == 'ECOTYPE'),
                    measurement_indicator_only=bool(g['measurement_only'] and block != 'ECOTYPE'),
                    train_backbone_Spearman=corr(g['train'], baseline_train, True) if baseline_train is not None else np.nan,
                    train_backbone_Pearson=corr(g['train'], baseline_train) if baseline_train is not None else np.nan,
                    outer_backbone_Spearman=corr(g['validation'], base_frame.risk_tau, True),
                    generator_outer_C=ratio(aa.sum(), bb.sum()), baseline_outer_C=fold_metrics[ev, rep, fold, reference]['C'],
                    validation_z_mean=float(np.mean(g['validation'])), validation_z_sd=float(np.std(g['validation'])),
                    validation_abs_z_gt3_fraction=float(np.mean(abs(g['validation']) > 3)), train_OOF_sd=float(g['scale'])))
        for i, g in enumerate(cached['generators']):
            for h in cached['generators'][i+1:]:
                a, b = sorted([g['block'], h['block']])
                unique = (slot, a, b)
                if unique not in unique_pairs:
                    unique_pairs.add(unique)
                    interblock_rows.append(dict(slot=slot, evaluation=ev, repeat=rep, fold=fold, block_a=a, block_b=b,
                        train_OOF_Spearman=corr(g['train'], h['train'], True), outer_Spearman=corr(g['validation'], h['validation'], True)))
        means = selection['main']['means']
        for mode, model in zip(['main', 'on'], selection['model_ids']):
            selected = selection[mode]['candidate']
            assert model in manifest
            expected_order = ['OFF', '10.0', '1.0', '0.1', '0.01'] if mode == 'main' else ['10.0', '1.0', '0.1', '0.01']
            assert selection[mode]['candidate_order'] == expected_order
            for candidate in expected_order:
                inner_scores = [s['C'] for s in selection['scores'] if s['candidate'] == candidate]
                assert len(inner_scores) == 3
                close(np.mean(inner_scores), selection[mode]['means'][candidate], 'original_selection_means', atol=1e-12)
            best = max(selection[mode]['means'].values())
            assert selected == next(k for k in expected_order if selection[mode]['means'][k] >= best-1e-10)
            q = frames[ev, rep, model].iloc[te]
            close(cached['survival'][selected], q[[f'survival_{j}' for j in range(12)]], 'selected_survival_OOF_identity', atol=1e-12)
            out, base = fold_metrics[ev, rep, fold, model], fold_metrics[ev, rep, fold, reference]
            gamma = np.zeros(len(active)) if selected == 'OFF' or not active else cached['fits'][selected]['model'].coef_
            correction_t, correction_v = xt @ gamma, xv @ gamma
            info = dict(model=model, reference=reference, branch=branch, stage=selection['stage'], slot=slot,
                evaluation=ev, repeat=rep, fold=fold, mode=mode, selected=selected,
                inner_C=means[selected], inner_reference_C=means['OFF'], inner_delta_C=means[selected]-means['OFF'],
                ON_best_inner_delta_C=selection['on']['means'][selection['on']['candidate']]-means['OFF'],
                outer_C=out['C'], outer_reference_C=base['C'], outer_delta_C=out['C']-base['C'],
                outer_delta_Brier_730=out['Brier_730']-base['Brier_730'], outer_delta_IBS=out['IBS']-base['IBS'],
                active_blocks=len(active), total_blocks=len(cached['generators']), degenerate=cached['degenerate'],
                correction_train_sd=float(np.std(correction_t)), correction_outer_sd=float(np.std(correction_v)),
                correction_outer_mean=float(np.mean(correction_v)),
                correction_vs_backbone_sd=ratio(np.std(correction_t), np.std(baseline_train)) if baseline_train is not None else np.nan,
                coefficient_l2=float(np.linalg.norm(gamma)))
            selection_rows.append(info)
            for g in cached['generators']:
                k = cached['active_blocks'].index(g['block']) if g['block'] in cached['active_blocks'] else None
                coefficient_rows.append(dict(model=model, reference=reference, branch=branch, stage=selection['stage'],
                    slot=slot, evaluation=ev, repeat=rep, fold=fold, mode=mode, selected=selected, block=g['block'],
                    coefficient=float(gamma[k]) if k is not None else 0., active=k is not None,
                    degenerate=g['degenerate'], measurement_only=g['measurement_only']))
        if (pno+1) % 150 == 0:
            stamp('cache_diagnosis_progress', procedures=pno+1, total=len(procedures), unique_generators=len(verified_generators))
    selections = save('selection_transfer_by_fold', selection_rows)
    coefficients = save('fusion_coefficients_by_fold', coefficient_rows)
    blocks = save('block_information_by_fold', block_rows)
    save('interblock_risk_correlations', interblock_rows)
    assert len(selections) == 2520 and selections.groupby('model').size().eq(30).all()
    assert len(base_train_vectors) == 60
    performance = tsv(ROOT / 'results/performance.tsv')
    paired = tsv(ROOT / 'results/paired_deltas.tsv')
    summaries = []
    for (model, ev), g in selections.groupby(['model', 'evaluation'], sort=False):
        info = manifest[model]
        pr = performance[(performance.model == model) & (performance.evaluation == ev)].iloc[0]
        pair = paired[(paired.model == model) & (paired.reference == refs[model]) & (paired.evaluation == ev)]
        assert len(pair) == 1
        pair = pair.iloc[0]
        on = g[g.selected != 'OFF']
        summaries.append(dict(model=model, stage=info['stage'], branch=info['branch'], evaluation=ev,
            reference=refs[model], selection_mode=info['selection'], folds=len(g), OFF_count=int((g.selected == 'OFF').sum()),
            **{'lambda_'+k+'_count': int((g.selected == k).sum()) for k in ['10.0', '1.0', '0.1', '0.01']},
            inner_gain_mean=g.inner_delta_C.mean(), outer_fold_gain_mean=g.outer_delta_C.mean(),
            inner_positive_folds=int((g.inner_delta_C > 1e-10).sum()), outer_positive_folds=int((g.outer_delta_C > 1e-10).sum()),
            inner_positive_outer_nonpositive=int(((g.inner_delta_C > 1e-10) & (g.outer_delta_C <= 1e-10)).sum()),
            inner_outer_gain_Spearman=corr(g.inner_delta_C, g.outer_delta_C, True),
            correction_vs_backbone_sd_median=float(g.correction_vs_backbone_sd.median()),
            ON_correction_vs_backbone_sd_median=float(on.correction_vs_backbone_sd.median()) if len(on) else np.nan,
            patient_or_source_pooled_C=pr.C, paired_pooled_delta_C=pair.delta_C, paired_CI_low=pair.CI_low,
            paired_CI_high=pair.CI_high, positive_repeats=pair.positive_repeats,
            Brier_noninferior=pair.Brier_noninferior, IBS_noninferior=pair.IBS_noninferior, stable_gain=pair.stable_gain))
    save('all_procedure_summary', summaries)
    coefficient_summary = []
    for (model, ev, block), q in coefficients.groupby(['model', 'evaluation', 'block'], sort=False):
        on = q[(q.selected != 'OFF') & q.active]
        plus, minus = int((on.coefficient > 1e-10).sum()), int((on.coefficient < -1e-10).sum())
        coefficient_summary.append(dict(model=model, evaluation=ev, block=block, folds=len(q), ON_active_folds=len(on),
            positive_ON_folds=plus, negative_ON_folds=minus, zero_ON_folds=len(on)-plus-minus,
            minority_sign_fraction=ratio(min(plus, minus), plus+minus),
            coefficient_mean_including_OFF=q.coefficient.mean(), coefficient_sd_including_OFF=q.coefficient.std(ddof=0),
            ON_coefficient_median=on.coefficient.median(), ON_abs_coefficient_median=on.coefficient.abs().median(),
            ON_coefficient_min=on.coefficient.min(), ON_coefficient_max=on.coefficient.max()))
    save('fusion_coefficient_summary', coefficient_summary)
    block_summary = []
    for (branch, ev, block), q in blocks.groupby(['branch', 'evaluation', 'block'], sort=False):
        nums = ['train_backbone_Spearman', 'train_backbone_Pearson', 'outer_backbone_Spearman', 'generator_inner_C',
                'generator_outer_C', 'validation_z_mean', 'validation_z_sd', 'validation_abs_z_gt3_fraction',
                'rank', 'raw_columns', 'support_deleted_columns', 'retained_columns']
        block_summary.append(dict(branch=branch, evaluation=ev, block=block, folds=len(q),
            degenerate_folds=int(q.degenerate.sum()), measurement_indicator_only_folds=int(q.measurement_indicator_only.sum()),
            native_indicator_folds=int(q.native_indicator_block.sum()),
            **{k+'_median': float(q[k].median()) for k in nums},
            train_backbone_abs_Spearman_median=float(q.train_backbone_Spearman.abs().median())))
    save('block_information_summary', block_summary)
    # Guard scientific inputs; diagnostic tables do not modify original manifests.
    for p, original in INPUTS.items():
        assert identity(p) == original, 'Input changed: ' + p
    for p, expected in hashes.items():
        assert sha(p) == expected, 'Input hash changed: ' + p
    assert not FIT_CALLS
    verification = dict(status='passed', elapsed_seconds=time.time()-start, patients=n, events=int(d.y['event'].sum()),
        OOF_rows=len(pred), models=len(manifest), new_procedures=84, complete_fusion_procedures=len(procedures),
        selection_fold_rows=len(selections), unique_outer_generators=len(verified_generators),
        unique_backbone_scopes=len(backbone_scopes), unique_branch_block_fold_rows=len(blocks),
        readable_inputs_unchanged=len(INPUTS), checks=dict(CHECKS), max_absolute_errors=dict(MAX_ERROR),
        fit_calls=FIT_CALLS, new_model_fits=0, PT4_started=False, historical_inputs_unchanged=True,
        scope='post_hoc_descriptive_no_new_selection', threadpools=threadpool_info(),
        affinity=sorted(os.sched_getaffinity(0)), code_sha256=sha(CODE/'diagnose.py'))
    write(OUT / 'input_identity_manifest.json', INPUTS)
    write(OUT / 'verification.json', verification)
    stamp('DIAGNOSIS_TABLES_COMPLETE', **verification)

if __name__ == '__main__':
    main()
