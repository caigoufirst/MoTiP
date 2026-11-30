"""Independent 80-digit GLS constructions; no change to model/design/cutoffs."""
import numpy as np
import mpmath as mp
def high_precision_pair(X):
    with mp.workdps(80):
        X=mp.matrix([[mp.mpf(float(t)) for t in row] for row in X])
        m=X.rows
        C=mp.eye(m)+mp.ones(m,m)
        W=mp.eye(m)-mp.ones(m,m)/(m+1)
        H1=mp.inverse(X.T*W*X)*X.T*W
        B=mp.inverse(mp.cholesky(C))
        Z=B*X
        H2=mp.matrix(3,m)
        for k in range(m):
            sol,_=mp.qr_solve(Z,B[:,k])
            for j in range(3):H2[j,k]=sol[j]
        one=np.array(H1.tolist(),float);two=np.array(H2.tolist(),float)
    assert np.allclose(one,two,atol=1e-14,rtol=1e-14),'Independent 80-digit H agreement failed'
    # H can contain exact mathematical zeros evaluated as ~1e-80 via different algorithms.
    # Downstream beta tolerance and exact integer-answer agreement remain mandatory.
    return one,two

