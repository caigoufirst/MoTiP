"""Training-only tissue feature transforms and a checked offset ridge Cox model."""
from pathlib import Path
import os, sys, json, hashlib, warnings
OLD = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_stage1_prediction_v1_20260922')
PREVIOUS = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_ratio_optimization_v1_20260922')
ROOT = Path('/data1/yixuandai/contextmotifsurv_v16_tissue_coarse_refinement_v1_20260923')
sys.path.insert(0, str(OLD/'vendor'))
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import logsumexp
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sklearn.model_selection import StratifiedKFold
import tissue_stage1_prediction as base
from stable_baseline import LogBreslow

def anchor_metadata(dictionary):
    """Rooted incidences; path roots are centers, others are all vertices."""
    groups = sorted(set(zip(dictionary.view, dictionary['shape'])))
    vocab = {}; ti = []; mult = []; gi = []; root_groups = []
    for j, row in enumerate(dictionary.itertuples()):
        obj = json.loads(row.canonical_json)
        states = obj['states']; degree = np.zeros(len(states), int)
        for pair, edge in zip(obj['pair_order'], obj['edge_codes']):
            if edge:
                for v in pair: degree[v] += 1
        roots = np.flatnonzero(degree == 2).tolist() if row.shape == 'open_path' else list(range(len(states)))
        if row.shape == 'open_path': assert len(roots) == 1
        root_states = [int(states[v]) for v in roots]
        for state in sorted(set(root_states)):
            key = (row.view, row.shape, state)
            if key not in vocab:
                vocab[key] = len(vocab); root_groups.append(key)
            ti.append(j); mult.append(root_states.count(state)); gi.append(vocab[key])
    return {'type': np.array(ti, int), 'multiplicity': np.array(mult, int),
            'conditional_group': np.array(gi, int),
            'global_group': np.array([groups.index(tuple(root_groups[g][:2])) for g in gi], int),
            'root_groups': root_groups, 'global_groups': groups}

class Data(base.Data):
    def __init__(self):
        super().__init__()
        self.counts = np.load(PREVIOUS/'inputs/counts.npy', mmap_mode='r')
        self.gi = np.load(PREVIOUS/'inputs/group_index.npy')
        self.totals = np.load(PREVIOUS/'inputs/totals.npy')
        self.dictionary = pd.read_parquet(OLD/'inputs/motif_dictionary.parquet')
        self.anchor = anchor_metadata(self.dictionary)
        assert self.counts.shape == (len(self.y), self.k)
        self.anchor_totals = {}
        for name in ['global', 'conditional']:
            groups = self.anchor[name+'_group']; out = np.zeros((len(self.y), groups.max()+1))
            # A small fixed incidence matrix avoids allocating a full rooted matrix.
            from scipy.sparse import csr_matrix
            mat = csr_matrix((self.anchor['multiplicity'], (self.anchor['type'], groups)),
                             shape=(self.k, groups.max()+1))
            out[:] = self.counts @ mat
            self.anchor_totals[name] = out
        self.zraw = np.column_stack([self.comp, np.log1p(self.totals)])

def standardizer(a, deduplicate=True):
    mu = a.mean(0); sd = a.std(0); keep = sd > 1e-12
    if deduplicate:
        seen = {}
        for j in np.flatnonzero(keep):
            x = np.ascontiguousarray(a[:, j]); key = hashlib.sha256(x.tobytes()).digest()
            if key in seen and np.array_equal(x, a[:, seen[key]]): keep[j] = False
            else: seen[key] = j
    ix = np.flatnonzero(keep)
    return ix, mu[ix], sd[ix]

def nuisance_matrix(data, state, rows):
    a = data.zraw[np.ix_(rows, state['zids'])]
    return np.column_stack([np.ones(len(rows)), (a-state['zmean'])/state['zscale']])

def raw_transform(data, state, rows):
    kind = state['kind']; ids = state['ids']; rows = np.asarray(rows, int)
    if kind == 'original': return np.asarray(data.x[np.ix_(rows, ids)])
    if kind in ['count', 'resid']:
        a = np.log1p(np.asarray(data.counts[np.ix_(rows, ids)], float))
        if kind == 'resid': a -= nuisance_matrix(data, state, rows) @ state['expected_coef']
        return a
    assert kind in ['global', 'conditional']
    groups = data.anchor[kind+'_group'][ids]
    count = np.asarray(data.counts[np.ix_(rows, data.anchor['type'][ids])], float)
    count *= data.anchor['multiplicity'][ids]
    denominator = data.anchor_totals[kind][np.ix_(rows, groups)]
    prior = state['prior']; kappa = state['kappa'][groups]
    a = np.broadcast_to(prior, count.shape).copy()
    np.divide(count+kappa*prior, denominator+kappa, out=a, where=(denominator+kappa)>0)
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1+1e-12
    return np.sqrt(a)

def factor_fit(data, tr, kind, strength=0., max_rank=4):
    """Only tr determines feature eligibility, moments, priors, residuals and PCA."""
    tr = np.asarray(tr, int); rows = np.arange(len(data.y))
    if kind == 'original':
        p = base.prepare(data, tr, rows, 'M0')
        state = {'kind': kind, 'ids': p['gids'], 'mean': p['mean'], 'scale': p['scale']}
        a = p['test']; groups = data.gi[state['ids'] % data.k]
    else:
        eligible = (np.sum(data.counts[tr] > 0, axis=0) >= max(10, int(np.ceil(.1*len(tr)))))
        state = {'kind': kind, 'strength': float(strength)}
        if kind in ['count', 'resid']:
            state['ids'] = np.flatnonzero(eligible)
            if kind == 'resid':
                ids, mu, sd = standardizer(data.zraw[tr])
                state.update(zids=ids, zmean=mu, zscale=sd)
                z = nuisance_matrix(data, state, tr)
                target = np.log1p(np.asarray(data.counts[np.ix_(tr, state['ids'])], float))
                penalty = np.diag(np.r_[0., np.full(z.shape[1]-1, len(tr)*.1)])
                state['expected_coef'] = np.linalg.solve(z.T@z+penalty, z.T@target)
            groups = data.gi[state['ids']]
        else:
            assert kind in ['global', 'conditional']
            ids = np.flatnonzero(eligible[data.anchor['type']]); state['ids'] = ids
            group_all = data.anchor[kind+'_group']
            summed = np.asarray(data.counts[tr], float).sum(0)[data.anchor['type']] * data.anchor['multiplicity']
            den = np.bincount(group_all, weights=summed)
            categories = np.bincount(group_all)
            state['prior'] = (summed[ids]+.5)/(den[group_all[ids]]+.5*categories[group_all[ids]])
            totals = data.anchor_totals[kind][tr]
            state['kappa'] = np.array([np.median(v[v>0]) if np.any(v>0) else 1. for v in totals.T])*strength
            groups = data.anchor['global_group'][ids]
        raw = raw_transform(data, state, rows)
        good, mu, sd = standardizer(raw[tr]); state['ids'] = state['ids'][good]
        if 'prior' in state: state['prior'] = state['prior'][good]
        if 'expected_coef' in state: state['expected_coef'] = state['expected_coef'][:, good]
        groups = groups[good]; state.update(mean=mu, scale=sd)
        a = (raw[:, good]-mu)/sd
    assert np.isfinite(a).all() and len(state['ids']) > 0
    state['blocks'] = []; scores = []; within = []; group_columns = []
    for group in sorted(set(groups.tolist())):
        ids = np.flatnonzero(groups == group); xt = a[np.ix_(tr, ids)]
        gram = xt@xt.T/len(tr)
        vals, u = eigh(gram, subset_by_index=(max(0, len(tr)-4), len(tr)-1), check_finite=False)
        order = np.argsort(-vals, kind='stable'); vals = vals[order]; u = u[:, order]
        if max_rank > 4:
            assert max_rank == 6
            extra_v, extra_u = eigh(gram, subset_by_index=(max(0, len(tr)-6), len(tr)-1), check_finite=False)
            extra_order = np.argsort(-extra_v, kind='stable')
            extra_v, extra_u = extra_v[extra_order], extra_u[:, extra_order]
            assert np.allclose(vals, extra_v[:4], rtol=1e-10, atol=1e-9)
            vals = np.r_[vals, extra_v[4:]]
            u = np.column_stack([u, extra_u[:, 4:]])
            assert np.max(np.abs(u.T@u-np.eye(len(vals)))) < 1e-7
        keep = vals > max(1e-10, vals.max()*1e-10); vals = vals[keep]; u = u[:, keep]
        if not len(vals): continue
        # Loadings include whitening; training score variance is exactly 1.
        load = (xt.T@u)/(np.sqrt(len(tr))*vals)
        sign = np.sign(load[np.argmax(np.abs(load), axis=0), np.arange(len(vals))]); sign[sign==0] = 1
        load *= sign
        block_scores = a[:, ids]@load
        assert np.allclose(block_scores[tr].std(0), 1., rtol=1e-7, atol=1e-9)
        state['blocks'].append({'group': int(group), 'positions': ids, 'loadings': load, 'eigenvalues': vals})
        scores.append(block_scores); within.extend(range(len(vals))); group_columns.extend([int(group)]*len(vals))
    state['within'] = np.array(within, int); state['factor_groups'] = np.array(group_columns, int)
    state['training_rows'] = tr.copy(); state['training_only'] = True
    return state, np.column_stack(scores)

def factor_transform(data, state, rows):
    a = (raw_transform(data, state, rows)-state['mean'])/state['scale']
    return np.column_stack([a[:, b['positions']]@b['loadings'] for b in state['blocks']])

def clinical_transform(data, state, rows):
    p = data.patients.iloc[rows]
    raw = np.column_stack([p.age.fillna(state['median']), p.male,
                          *[p.stage.eq(s) for s in ('II','III','IV','unknown')], p.age.isna()]).astype(float)
    return (raw[:, state['ids']]-state['mean'])/state['scale']

def clinical_fit(data, tr):
    rows = np.arange(len(data.y)); p = base.prepare(data, tr, rows, 'P0')
    state = {'ids': p['gids']+7, 'mean': p['mean'], 'scale': p['scale'], 'median': p['age_imputation']}
    model = CoxPHSurvivalAnalysis(alpha=0., ties='breslow', n_iter=200, tol=1e-9)
    issue=None; w=[]
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); model.fit(p['train'], data.y[tr])
        if not np.isfinite(model.coef_).all():issue='nonfinite library coefficients'
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as ex:issue=repr(ex)
    numerical={'solver':'original library CoxPH','fallback':False}
    if issue is not None or w:
        # Identical unpenalized Breslow objective, evaluated by logsumexp.
        # This is a numerical fallback; no ridge, clipping or extra covariates.
        model=RidgeCox(0.).fit(p['train'],data.y[tr],np.zeros(p['train'].shape[1]))
        numerical={'solver':'logsumexp unpenalized Breslow L-BFGS','fallback':True,
                   'library_error':issue,'library_warnings':sorted(set(str(v.message) for v in w)),
                   'gradient_inf':model.gradient_inf_,'iterations':model.n_iter_,
                   'max_abs_coefficient':float(np.max(np.abs(model.coef_)))}
    eta = model.predict(p['test']); baseline = LogBreslow(eta[tr], data.y[tr])
    return {'state': state, 'model': model, 'baseline': baseline,'numerical':numerical}, p['test'], eta

def offset_values(clinical, eta, tau):
    b = clinical['baseline']; j = np.searchsorted(b.unique_times_, tau, side='right')-1
    assert j >= 0 and np.isfinite(b.log_cumulative_hazard_[j])
    return eta+b.log_cumulative_hazard_[j]

def crossfit_offsets(data, tr, seed):
    tr = np.asarray(tr, int); result = np.full(len(tr), np.nan); mapping = []
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    for a, b in cv.split(tr, data.y['event'][tr]):
        assert not set(tr[a])&set(tr[b])
        model, _, eta = clinical_fit(data, tr[a])
        result[b] = offset_values(model, eta[tr[b]], data.tau)
        mapping.append({'train': tr[a].tolist(), 'validation': tr[b].tolist(),'numerical':model['numerical']})
    assert np.isfinite(result).all()
    return result, mapping

def composition_fit(data, tr):
    ids, mu, sd = standardizer(data.comp[tr]); state = {'ids': ids, 'mean': mu, 'scale': sd}
    return state, (data.comp[:, ids]-mu)/sd

def survival(baseline, eta, grid):
    j = np.searchsorted(baseline.unique_times_, grid, side='right')-1
    logh = np.full(len(grid), -np.inf); good = j >= 0
    logh[good] = baseline.log_cumulative_hazard_[j[good]]
    value = np.asarray(eta)[:, None]+logh
    out = np.zeros(value.shape); finite = value < np.log(np.finfo(float).max)
    out[finite] = np.exp(-np.exp(value[finite]))
    assert np.isfinite(out).all() and (np.diff(out, axis=1) <= 1e-12).all()
    return out

class CoxObjective:
    def __init__(self, x, y, penalty, lam, offset=None):
        self.x = np.asarray(x, float); self.event = y['event'].astype(float)
        times = np.unique(y['time'][y['event']]); self.nevents = self.event.sum()
        assert self.nevents > 0
        self.mask = y['time'][None, :] >= times[:, None]
        self.deaths = np.array([np.sum(y['event'] & (y['time']==t)) for t in times])
        self.penalty = np.asarray(penalty)*lam
        self.offset = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
    def __call__(self, beta):
        eta = self.x@beta+self.offset
        z = np.where(self.mask, eta, -np.inf); lr = logsumexp(z, axis=1)
        probability = np.exp(z-lr[:, None])
        residual = self.deaths@probability-self.event
        value = (self.deaths@lr-self.event@eta)/self.nevents + .5*np.sum(self.penalty*beta*beta)
        gradient = self.x.T@residual/self.nevents + self.penalty*beta
        return float(value), gradient

class RidgeCox:
    def __init__(self, lam): self.lam = float(lam)
    def fit(self, x, y, penalty, offset=None):
        objective = CoxObjective(x, y, penalty, self.lam, offset)
        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                          options={'maxiter': 2000, 'gtol': 1e-7, 'ftol': 1e-12, 'maxls': 50})
        self.coef_ = result.x; self.gradient_inf_ = float(np.max(np.abs(objective(result.x)[1])))
        self.n_iter_ = int(result.nit); self.optimizer_success_ = bool(result.success)
        self.initial_gradient_inf_ = self.gradient_inf_; self.initial_message_ = str(result.message)
        self.polished_ = False; self.newton_iterations_ = 0
        if not result.success or self.gradient_inf_ > 2e-5:
            # Same event-normalized Breslow + ridge objective and acceptance bound.
            # Only failed fits enter exact-Hessian Newton polishing; successful fits are untouched.
            beta=result.x.copy(); self.polished_=True
            for iteration in range(50):
                value,grad=objective(beta)
                if np.max(np.abs(grad))<=1e-7:break
                eta=objective.x@beta+objective.offset
                z=np.where(objective.mask,eta,-np.inf);prob=np.exp(z-logsumexp(z,axis=1)[:,None])
                weights=(objective.deaths@prob)/objective.nevents;means=prob@objective.x
                hess=objective.x.T@(weights[:,None]*objective.x)-means.T@((objective.deaths/objective.nevents)[:,None]*means)
                hess+=np.diag(objective.penalty)
                try:step=np.linalg.solve(hess,grad)
                except np.linalg.LinAlgError:step=np.linalg.lstsq(hess,grad,rcond=1e-12)[0]
                if not np.isfinite(step).all() or grad@step<=0:step=grad
                accepted=False
                for power in range(45):
                    trial=beta-step*(.5**power);fv,gv=objective(trial)
                    if np.isfinite(fv) and (fv<=value-1e-4*(.5**power)*(grad@step) or
                        (fv<=value+1e-12 and np.max(abs(gv))<np.max(abs(grad)))):
                        beta=trial;accepted=True;break
                self.newton_iterations_=iteration+1
                if not accepted:break
            self.coef_=beta;self.gradient_inf_=float(np.max(abs(objective(beta)[1])))
            self.optimizer_success_=bool(np.isfinite(beta).all() and np.isfinite(objective(beta)[0]) and self.gradient_inf_<=2e-5)
        if not self.optimizer_success_ or not np.isfinite(self.coef_).all() or self.gradient_inf_ > 2e-5:
            raise RuntimeError(f'Invalid ridge Cox fit: {result.message}, gradient={self.gradient_inf_}')
        self.penalty_ = np.asarray(penalty); return self
    def predict(self, x): return np.asarray(x)@self.coef_
