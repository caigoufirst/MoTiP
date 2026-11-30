"""Post-failure technical diagnosis only; no new simulation or endpoint selection."""
from common import *
import mpmath as mp

def main():
    check_locks();mp.mp.dps=80
    did='TCGA-HU-8244__M-ID__0__2';d=next(d for d in read(OUT/'OBSERVATION_LOCK.json')['designs'] if d['design_id']==did)
    X=np.array(d['X'],float);assert X.shape==(2,3)
    A=mp.matrix([[mp.mpf(float(v)) for v in row] for row in X])
    # Full row rank: the unique minimum-norm interpolator is A' (A A')^-1.
    H=A.T*(A*A.T)**-1;C=mp.eye(2)+mp.ones(2);V=H*C*H.T
    target=np.array(V.tolist(),float)
    r=np.load(RUN/'datasets'/d['patient_id']/'RECOVERY.npz');i=r['design_ids'].tolist().index(did);mainV=r['covariance_unit'][i]
    np.testing.assert_allclose(SIGMAS[-1]**2*mainV,SIGMAS[-1]**2*target,atol=1e-10,rtol=1e-12)
    np.testing.assert_allclose(mainV[0,0],target[0,0],atol=1e-10,rtol=1e-12)
    js(OUT/'HIGH_PRECISION_COVARIANCE_AUDIT.json',dict(at=now(),passed=True,decimal_precision=80,
        design_id=did,rank=2,identified_coordinates=['A'],high_precision_GLS_mappings=1,matrix_inverse_calls=1,
        formula='H = X.T * inverse(X * X.T) for full row-rank X; Cov = H C H.T',
        V_unit_80digit=[[mp.nstr(V[j,k],80) for k in range(3)] for j in range(3)],
        main_V_unit=mainV,maximum_unit_difference=float(np.max(abs(mainV-target))),
        actual_max_sigma_covariance_difference=float(np.max(abs((mainV-target)*SIGMAS[-1]**2))),
        A_variance_relative_difference=float(abs(mainV[0,0]-target[0,0])/abs(target[0,0])),
        actual_covariance_and_estimable_A_variance_default_tolerance_pass=True,
        scientific_settings_changed=False,new_simulated_responses=0))
    log('HIGH_PRECISION_COVARIANCE_ACCEPTED')
if __name__=='__main__':main()
