"""The same Breslow estimator evaluated with log-sums; no coefficient fitting."""
import numpy as np
from sksurv.functions import StepFunction

class LogBreslow:
    def __init__(self, eta, y):
        # Add risks from the longest follow-up down: never subtract nearly equal sums.
        order=np.argsort(-y['time'],kind='stable')
        times=y['time'][order];events=y['event'][order].astype(int);eta=np.asarray(eta)[order]
        ends=np.r_[np.flatnonzero(times[:-1]!=times[1:]),len(times)-1]
        starts=np.r_[0,ends[:-1]+1];deaths=np.add.reduceat(events,starts)
        log_risk=np.logaddexp.accumulate(eta)[ends]
        increments=np.full(len(deaths),-np.inf);positive=deaths>0
        increments[positive]=np.log(deaths[positive])-log_risk[positive]
        self.unique_times_=times[ends][::-1]
        self.log_cumulative_hazard_=np.logaddexp.accumulate(increments[::-1])
        assert np.all(np.diff(self.unique_times_)>0)

    def get_survival_function(self, linear_predictor):
        out=np.empty(len(linear_predictor),dtype=object)
        for i,eta in enumerate(linear_predictor):
            log_hazard=self.log_cumulative_hazard_+eta
            # exp(-exp(log_hazard)) tends to zero; avoid overflowing the inner exp.
            values=np.zeros(len(log_hazard));finite=log_hazard<np.log(np.finfo(float).max)
            values[finite]=np.exp(-np.exp(log_hazard[finite]))
            assert np.isfinite(values).all() and (np.diff(values)<=0).all()
            out[i]=StepFunction(self.unique_times_,values)
        return out

    def get_cumulative_hazard_function(self, linear_predictor):
        out=np.empty(len(linear_predictor),dtype=object)
        for i,eta in enumerate(linear_predictor):
            with np.errstate(over='ignore'):values=np.exp(self.log_cumulative_hazard_+eta)
            out[i]=StepFunction(self.unique_times_,values)
        return out

def attach(model,x,y):
    # Match the public Coxnet linear predictor, including its training centering offset.
    model._baseline_models=tuple(LogBreslow(model.predict(x,alpha=float(a)),y) for a in model.alphas_)
    model.fit_baseline_model=True
    model.baseline_numerics_='Breslow log-domain reverse accumulated risk sums; coefficients and alpha unchanged'
    return model
