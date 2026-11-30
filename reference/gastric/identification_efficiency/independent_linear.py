"""High-precision eigensystem audit of the same numeric X/y contract; no SVD."""
import numpy as np
import mpmath as mp

def recover_eigen(X,y):
    X=np.asarray(X,float);y=np.asarray(y,float)
    if y.ndim==1:y=y[:,None]
    with mp.workdps(80):
        xx=mp.matrix(X.tolist()) if len(X) else mp.matrix(0,3)
        yy=mp.matrix(y.tolist()) if len(y) else mp.matrix(0,y.shape[1])
        gram=xx.T*xx
        eigen,vec=mp.eigsy(gram)
        largest=max([mp.mpf('0'),*list(eigen)])
        selected=[j for j in range(3) if eigen[j]>largest*mp.mpf('1e-16') and eigen[j]>0]
        inverse=mp.zeros(3);projection=mp.zeros(3)
        for j in selected:
            v=vec[:,j];outer=v*v.T;projection+=outer;inverse+=outer/eigen[j]
        beta=inverse*xx.T*yy
        residual=[mp.sqrt(sum((mp.mpf(int(i==j))-projection[i,j])**2 for i in range(3))) for j in range(3)]
        identifiable=np.array([r<=mp.mpf('1e-8') for r in residual],bool)
        array=np.array([[float(beta[i,j]) for j in range(y.shape[1])] for i in range(3)])
        return dict(beta=array,rank=len(selected),identifiable=identifiable,coordinate_residuals=np.array([float(r) for r in residual]))
