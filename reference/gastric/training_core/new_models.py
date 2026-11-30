"""Checked weighted Breslow regression; all weights are learned in the current training set."""
from methods import *

def source_weights(sites):
    _,ix,count=np.unique(sites,return_inverse=True,return_counts=True)
    w=1/np.sqrt(count[ix].astype(float));w/=w.mean();w=np.clip(w,.5,2.);return w/w.mean()

def truncate(y,tau):
    out=y.copy();out['event'] &= out['time']<=tau;out['time']=np.minimum(out['time'],tau)
    assert out['event'].sum()>0;return out

class WeightedObjective(CoxObjective):
    def __init__(self,x,y,penalty,lam,weights,offset=None):
        super().__init__(x,y,penalty,lam,offset)
        self.weights=np.asarray(weights);assert self.weights.shape==(len(y),) and (self.weights>0).all()
        self.logw=np.log(self.weights);self.event=y['event']*self.weights;self.nevents=self.event.sum()
        times=np.unique(y['time'][y['event']]);self.deaths=np.array([self.event[y['time']==t].sum() for t in times])
    def __call__(self,beta):
        eta=self.x@beta+self.offset;z=np.where(self.mask,eta+self.logw,-np.inf);lr=logsumexp(z,axis=1)
        p=np.exp(z-lr[:,None]);residual=self.deaths@p-self.event
        value=(self.deaths@lr-self.event@eta)/self.nevents+.5*np.sum(self.penalty*beta*beta)
        return float(value),self.x.T@residual/self.nevents+self.penalty*beta
    def hessian(self,beta):
        eta=self.x@beta+self.offset;z=np.where(self.mask,eta+self.logw,-np.inf);p=np.exp(z-logsumexp(z,axis=1)[:,None])
        weights=(self.deaths@p)/self.nevents;means=p@self.x
        return self.x.T@(weights[:,None]*self.x)-means.T@((self.deaths/self.nevents)[:,None]*means)+np.diag(self.penalty)

class WeightedCox(RidgeCox):
    def fit(self,x,y,penalty,weights,offset=None):
        obj=WeightedObjective(x,y,penalty,self.lam,weights,offset)
        result=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':2000,'gtol':1e-7,'ftol':1e-12,'maxls':50})
        self.coef_=result.x;self.gradient_inf_=float(np.max(abs(obj(result.x)[1])));self.n_iter_=int(result.nit)
        self.initial_gradient_inf_=self.gradient_inf_;self.initial_message_=str(result.message)
        self.polished_=False;self.newton_iterations_=0;self.optimizer_success_=bool(result.success)
        if not result.success or self.gradient_inf_>2e-5:
            beta=result.x.copy();self.polished_=True
            for i in range(50):
                value,grad=obj(beta)
                if np.max(abs(grad))<=1e-7:break
                hess=obj.hessian(beta)
                try:step=np.linalg.solve(hess,grad)
                except np.linalg.LinAlgError:step=np.linalg.lstsq(hess,grad,rcond=1e-12)[0]
                if not np.isfinite(step).all() or grad@step<=0:step=grad
                accepted=False
                for power in range(45):
                    trial=beta-step*(.5**power);fv,gv=obj(trial)
                    if np.isfinite(fv) and (fv<=value-1e-4*(.5**power)*(grad@step) or (fv<=value+1e-12 and np.max(abs(gv))<np.max(abs(grad)))):
                        beta=trial;accepted=True;break
                self.newton_iterations_=i+1
                if not accepted:break
            self.coef_=beta;self.gradient_inf_=float(np.max(abs(obj(beta)[1])))
            self.optimizer_success_=bool(np.isfinite(beta).all() and np.isfinite(obj(beta)[0]) and self.gradient_inf_<=2e-5)
        if not self.optimizer_success_ or not np.isfinite(self.coef_).all() or self.gradient_inf_>2e-5:
            raise RuntimeError(f'Weighted Cox failed: {result.message}; gradient={self.gradient_inf_}')
        self.penalty_=np.asarray(penalty);self.weights_=np.asarray(weights);return self
