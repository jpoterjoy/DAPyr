'''EnSRF_update options use_numba / fused / sparse: numba agrees with numpy to rounding (dot-product summation order),
fused is bit-identical to use_numba at 1, 4 and 8 numba threads, sparse is bit-identical to dense with Gaspari-Cohn
localization (numba paths; to rounding for numpy), for all inflation flags (Anderson 2009 in numba with use_numba).'''
import sys
import unittest
import warnings
sys.path.insert(0, "src")
import numba
import numpy as np
import DAPyr as dap
from DAPyr import MISC, INFLATION

try:
    import jax  # noqa: F401
    import pyqg_jax  # noqa: F401
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

THREADS = sorted({1, min(4, numba.config.NUMBA_NUM_THREADS), min(8, numba.config.NUMBA_NUM_THREADS)})
PATHS = (dict(), dict(use_numba=True), dict(fused=True), dict(sparse=True), dict(use_numba=True, sparse=True),
         dict(fused=True, sparse=True))


def _setup(Nx=40, Ne=40, seed=0, roi=0.1, loc_fn='gc', step=2):
    rng = np.random.default_rng(seed)
    xf = rng.normal(size=(Nx, Ne)) + 0.3 * rng.standard_t(3, size=(Nx, Ne))
    obs = np.arange(0, Nx, step)
    H = np.zeros((len(obs), Nx)); H[np.arange(len(obs)), obs] = 1.0
    C = MISC.create_periodic(roi, Nx, 1 / Nx, loc_fn)[obs]
    hx = H @ xf
    y = hx[:, 0] + rng.normal(size=len(obs))
    return xf, hx, y, C, C @ H.T


def _run(case, inf_flag=0, qc=None, **kw):
    xf, hx, y, C, HCH = case
    Ny, Nx = C.shape
    infl = dict(gamma=0.3, infs=np.full(Nx, 1.1), infs_y=np.full(Ny, 1.1), var_infs=np.full(Nx, 0.6),
                var_infs_y=np.full(Ny, 0.6))
    qc = np.zeros(Ny) if qc is None else qc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # Anderson 2009: 0/0 where the localization is 0
        out = dap.DA.EnSRF_update(xf.copy(), hx.copy(), y.copy(), C, HCH, 1.0, inf_flag, 0, qc, **infl, **kw)
    return [np.asarray(o) for o in out[:-1]]


def _rel(a, b):
    return np.max(np.abs(a - b)) / np.max(np.abs(a))


CASES = (('gauss', 0.005, 40), ('gc', 0.1, 40), ('gc', 0.1, 100))   # Ne 100: two blocks in the self-variance sum


class TestEnSRFFast(unittest.TestCase):
    def tearDown(self):
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

    def test_numba_matches_numpy(self):
        for loc_fn, roi, Ne in CASES:
            case = _setup(Ne=Ne, roi=roi, loc_fn=loc_fn)
            for inf_flag in (0, 1, 2, 3):
                a = _run(case, inf_flag)
                for kw in PATHS[1:]:
                    b = _run(case, inf_flag, **kw)
                    # Anderson 2009: the quadratic-root update cancels badly where loc_gamma is tiny (Gaussian tails):
                    # the numpy code itself moves by ~2e-9 when xf is perturbed by 1e-16 relative noise
                    tol = 1e-12 if inf_flag != 3 else 1e-7
                    for u, v in zip(a, b):
                        self.assertLess(_rel(u, v), tol, (loc_fn, Ne, inf_flag, kw))

    def test_fused_bit_identical_any_threads(self):
        for loc_fn, roi, Ne in CASES:
            case = _setup(Ne=Ne, roi=roi, loc_fn=loc_fn, seed=3)
            for inf_flag in (0, 1, 2, 3):
                ref = _run(case, inf_flag, use_numba=True)
                for nt in THREADS:
                    numba.set_num_threads(nt)
                    for kw in (dict(use_numba=True), dict(fused=True), dict(use_numba=True, fused=True)):
                        b = _run(case, inf_flag, **kw)
                        self.assertTrue(all(np.array_equal(u, v) for u, v in zip(ref, b)), (loc_fn, Ne, inf_flag, nt, kw))

    def test_sparse_equals_dense_gc(self):
        for Ne, roi in ((40, 0.1), (100, 0.05)):
            case = _setup(Ne=Ne, roi=roi, loc_fn='gc', seed=5)
            self.assertTrue(np.mean(case[3] == 0) > 0.5)
            for inf_flag in (0, 1, 2, 3):
                for nt in THREADS:
                    numba.set_num_threads(nt)
                    for kw in (dict(use_numba=True), dict(fused=True)):
                        a = _run(case, inf_flag, **kw)
                        b = _run(case, inf_flag, sparse=True, **kw)
                        self.assertTrue(all(np.array_equal(u, v) for u, v in zip(a, b)), (Ne, inf_flag, nt, kw))
                a = _run(case, inf_flag)
                b = _run(case, inf_flag, sparse=True)
                for u, v in zip(a, b):
                    self.assertLess(_rel(u, v), 1e-12 if inf_flag != 3 else 1e-9, (Ne, inf_flag))

    def test_anderson_numba(self):
        xf, hx, y, C, HCH = _setup(seed=7, roi=0.1, loc_fn='gc')
        g0, s0 = np.full(xf.shape[0], 1.1), np.full(xf.shape[0], 0.6)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            a = INFLATION.do_Anderson2009(xf, hx, y[:, None], g0, s0, C, 1.0)
            b = INFLATION.do_Anderson2009(xf, hx, y[:, None], g0, s0, C, 1.0, use_numba=True)
            c = INFLATION.do_Anderson2009(xf, hx, y[:, None], g0, s0, C, 1.0, use_numba=True, sparse=True)
        self.assertTrue(np.any(a[1] > 1.0))          # inflation actually updated
        self.assertLess(_rel(a[1], b[1]), 1e-9)
        self.assertLess(_rel(a[0], b[0]), 1e-9)
        self.assertTrue(np.array_equal(a[2], b[2]))
        self.assertTrue(all(np.array_equal(u, v) for u, v in zip(b, c)))

    def test_inputs_unchanged(self):
        case = _setup()
        copies = [np.copy(c) for c in case]
        for kw in PATHS:
            dap.DA.EnSRF_update(case[0], case[1], case[2], case[3], case[4], 1.0, 0, 0, np.zeros(len(case[2])), **kw)
            self.assertTrue(all(np.array_equal(u, v) for u, v in zip(case, copies)), kw)


class TestEnSRFQC(unittest.TestCase):
    def test_failed_obs_not_assimilated(self):
        # QC-failed observations are skipped (update and Anderson inflation): same result as removing their rows
        for loc_fn, roi in (('gauss', 0.005), ('gc', 0.1)):
            xf, hx, y, C, HCH = _setup(seed=9, roi=roi, loc_fn=loc_fn)
            Ny = len(y)
            qc = np.zeros(Ny); qc[[1, 4, 5, 12]] = 1
            keep = qc == 0
            sub = (xf, hx[keep], y[keep], C[keep], HCH[np.ix_(keep, keep)])
            for inf_flag in (0, 1, 2, 3):
                for kw in PATHS:
                    a = _run((xf, hx, y, C, HCH), inf_flag, qc=qc, **kw)
                    b = _run(sub, inf_flag, **kw)
                    self.assertLess(_rel(b[0], a[0]), 1e-12 if inf_flag != 3 else 1e-7, (loc_fn, inf_flag, kw))
                    if inf_flag == 3:
                        self.assertLess(_rel(b[1], a[1]), 1e-7, (loc_fn, kw))   # state inflation
                        self.assertTrue(np.array_equal(a[3], b[3]))               # variances unchanged
                    c = _run((xf, hx, y, C, HCH), inf_flag, **kw)
                    self.assertGreater(_rel(c[0], a[0]), 1e-6)                    # the failed obs mattered

class TestEnSRFCycled(unittest.TestCase):
    def _cycle(self, base, paths):
        out = []
        for opts in paths:
            p = dict(base); p.update(opts)
            e = dap.Expt('f', p)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                self.assertEqual(dap.runDA(e), 'completed')
            out.append((e.rmse.copy(), e.x_ensmean.copy(), e.spread.copy()))
        return out

    def test_l96(self):
        base = dict(model_flag=1, expt_flag=0, Ne=20, T=6, seed=11, obf=2, numPool=2)
        for loc_fn, roi in (('gauss', 0.005), ('gc', 0.1)):
            for inf_flag in (0, 1, 3):
                b = dict(base, loc_fn=loc_fn, roi=roi, inf_flag=inf_flag, gamma=0.3)
                outs = self._cycle(b, (dict(), dict(use_numba=True), dict(fused=True), dict(fused=True, sparse=True)))
                # numpy vs numba: equal to rounding; Anderson 2009 (inf_flag 3) is ill-conditioned and amplifies the
                # rounding differences (observed on x86: ~1e-9 relative over 6 cycles)
                for u, v in zip(outs[0], outs[1]):
                    if inf_flag == 3:
                        self.assertLess(np.max(np.abs(u - v)) / np.max(np.abs(u)), 1e-6, (loc_fn, inf_flag))
                    else:
                        self.assertTrue(np.allclose(u, v, rtol=1e-8, atol=1e-10), (loc_fn, inf_flag))
                for k in (2, 3) if loc_fn == 'gc' else (2,):
                    for u, v in zip(outs[1], outs[k]):
                        self.assertTrue(np.array_equal(u, v), (loc_fn, inf_flag, k))

    @unittest.skipUnless(HAVE_JAX, 'jax / pyqg-jax not installed')
    def test_qg(self):
        base = dict(model_flag=3, model_params={'qg_nx': 16, 'qg_spinup': 200}, h_flag=3, Ne=10, T=3, seed=3,
                    obf_x=2, obf_y=2, roi_x=100e3, roi_y=100e3, expt_flag=0, loc_fn='gc',
                    true_obs_err_params={'mu': 0, 'sigma': 0.5}, assumed_obs_err_params={'mu': 0, 'sigma': 0.5})
        for inf_flag in (0, 3):
            outs = self._cycle(dict(base, inf_flag=inf_flag),
                               (dict(), dict(use_numba=True), dict(fused=True), dict(fused=True, sparse=True)))
            # Anderson 2009 is discontinuous in this regime (numpy itself jumps between roots when xf is perturbed
            # by 1e-16), so numpy vs numba is compared without inflation only
            if inf_flag == 0:
                for u, v in zip(outs[0], outs[1]):
                    self.assertTrue(np.allclose(u, v, rtol=1e-8, atol=1e-10), inf_flag)
            for k in (2, 3):
                for u, v in zip(outs[1], outs[k]):
                    self.assertTrue(np.array_equal(u, v), (inf_flag, k))


if __name__ == "__main__":
    unittest.main()
