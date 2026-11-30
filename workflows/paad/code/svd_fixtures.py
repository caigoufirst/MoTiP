"""Numerical recovery tests using known full-rank and rank-deficient matrices."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
from algorithms.svd_primitives import full_svd
from common import write,now,sha,log

def run(c):
    checks=[];rng=np.random.default_rng(2026103101)
    with threadpool_limits(limits=1):
        a=rng.normal(size=(96,64));expected=np.linalg.svd(a,full_matrices=False)
        actual=full_svd(a);assert all(np.array_equal(x,y) for x,y in zip(expected,actual[:3]))
        assert not actual[3]['fallback_used'];checks.append(dict(name='successful_original_path_bitwise_exact',passed=True))
        for rows,columns in [(80,96),(96,80)]:
            a=rng.normal(size=(rows,12))@rng.normal(size=(12,columns))
            old=np.linalg.svd(a,full_matrices=False)
            with patch('numpy.linalg.svd',side_effect=np.linalg.LinAlgError('fixture primary failure')):u,s,v,receipt=full_svd(a)
            assert len(s)==min(a.shape) and receipt['fallback_used']
            assert np.allclose((u*s)@v,a,atol=1e-11,rtol=1e-12)
            assert np.allclose(s,old[1],atol=1e-11,rtol=1e-12)
            assert np.allclose(v[:12].T@v[:12],old[2][:12].T@old[2][:12],atol=1e-12,rtol=1e-12)
            checks.append(dict(name=f'full_rank_deficient_{rows}x{columns}',passed=True,receipt=receipt))
        with patch('numpy.linalg.svd',side_effect=np.linalg.LinAlgError('fixture primary failure')):u,s,v,receipt=full_svd(np.zeros((8,12)))
        assert np.array_equal(s,np.zeros(8)) and receipt['relative_reconstruction_error']==0
        checks.append(dict(name='zero_matrix_full_factors',passed=True))
        try:full_svd(np.array([[np.nan]]))
        except ValueError:checks.append(dict(name='invalid_matrix_rejected_without_repair',passed=True))
        else:raise AssertionError('nonfinite matrix accepted')
        with patch('numpy.linalg.svd',side_effect=np.linalg.LinAlgError('fixture primary failure')),patch('scipy.linalg.svd',side_effect=np.linalg.LinAlgError('fixture secondary failure')):
            try:full_svd(np.eye(4))
            except np.linalg.LinAlgError:checks.append(dict(name='secondary_failure_propagated',passed=True))
            else:raise AssertionError('failed complete solve was hidden')
    result=dict(at=now(),passed=True,checks=checks,source_sha256=sha(__file__),all_inputs_synthetic=True)
    write(Path(c['work_root'])/'audit/SVD_FIXTURES.json',result);log('SVD_FIXTURES',passed=True,checks=len(checks));return result
