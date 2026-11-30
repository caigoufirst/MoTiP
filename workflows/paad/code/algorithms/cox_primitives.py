from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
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
