'''Fused LPF pass (lpf_update(..., fused=True)): agrees with the use_numba=True path (dense and sparse, Gaussian
and Gaspari-Cohn localization, one and several tempering passes, 2 and 4 moments, rehx), at 1 and 4 numba threads,
including the random stream left behind; quantile-mapping merge falls back to the per-observation loop.
Same arithmetic and random draws, but the compiled code may round differently (bit-identical on Apple M1; on x86
the two paths differ by up to ~1e-9 relative in one update), so results are compared to a tolerance: UPDATE_TOL for
one update, CYCLE_TOL for a few cycles (where differences grow chaotically; a flipped resampling decision would
give O(1) differences and still fail).'''
import sys
import unittest
sys.path.insert(0, "src")
import numba
import numpy as np
import DAPyr as dap
from DAPyr import MISC

try:
    import jax  # noqa: F401
    import pyqg_jax  # noqa: F401
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False

THREADS = sorted({1, min(4, numba.config.NUMBA_NUM_THREADS)})


def _setup(Nx=40, Ne=30, seed=0, roi=0.005, loc_fn='gauss'):
    rng = np.random.default_rng(seed)
    xf = rng.normal(size=(Nx, Ne)) + 0.3 * rng.standard_t(3, size=(Nx, Ne))
    obs = np.arange(0, Nx, 2)
    H = np.zeros((len(obs), Nx)); H[np.arange(len(obs)), obs] = 1.0
    C = MISC.create_periodic(roi, Nx, 1 / Nx, loc_fn)[obs]
    L = dap.OBS_ERRORS.get_likelihood(0, {'mu': 0, 'sigma': 1})
    return xf, H, C, L


def _run(xf, H, C, L, seed, **kw):
    r = np.random.default_rng(seed); d = {}
    Ne = xf.shape[1]
    xa, e = dap.DA.lpf_update(xf, H @ xf, H @ xf[:, :1] + 1.0, H, C, 0.4 * Ne, 0.0, kw.pop('maxiter', 1), 0, 0,
                              np.zeros(len(H)), L, rng=r, diag=d, **kw)
    return xa, e, r.random(), d


UPDATE_TOL = 1e-7    # max |a - b| / max |a| for one update (observed on x86: <= 2e-9 states, 8e-9 beta)
CYCLE_TOL = 1e-3     # the same over a few cycles (observed on x86: <= 2e-5)


def _rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    ok = ~np.isnan(a)
    if not ok.any():
        return 0.0
    return float(np.max(np.abs(a[ok] - b[ok])) / max(np.max(np.abs(a[ok])), 1e-300))


def _same(a, b):
    return (_rel(a[0], b[0]) <= UPDATE_TOL and a[1] == b[1] and a[2] == b[2]
            and all(_rel(u, v) <= UPDATE_TOL for u, v in zip(a[3]['uniq'], b[3]['uniq']))
            and all(_rel(u, v) <= UPDATE_TOL for u, v in zip(a[3]['beta'], b[3]['beta'])))


class TestPairwiseSum(unittest.TestCase):
    def test_matches_numpy(self):
        rng = np.random.default_rng(1)
        for n in list(range(1, 300)) + [1000, 1808, 3600, MISC.PW_MAX_N]:
            a = rng.standard_normal(n) * 10.0**rng.integers(-5, 5, n); b = rng.standard_normal(n); m = 0.3
            self.assertEqual(MISC.np_sum_nb(a, b, 0., 0), np.sum(a))
            self.assertEqual(MISC.np_sum_nb(a, b, 0., 1), np.sum(a * b))
            self.assertEqual(MISC.np_sum_nb(a, b, 0., 2), np.sum(a**2))
            self.assertEqual(MISC.np_sum_nb(a, b, m, 3), np.sum(a * (b - m)**2))


class TestFusedUpdate(unittest.TestCase):
    def tearDown(self):
        numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

    def test_bit_identical_to_numba_path(self):
        for nt in THREADS:
            numba.set_num_threads(nt)
            for loc_fn, roi in (('gauss', 0.005), ('gc', 0.1)):
                for sparse in (False, True):
                    for maxiter in (1, 3):
                        for nm in (4, 2):
                            xf, H, C, L = _setup(seed=maxiter + nm, roi=roi, loc_fn=loc_fn)
                            kw = dict(maxiter=maxiter, n_moments=nm, sparse=sparse, use_numba=True)
                            a = _run(xf, H, C, L, 7, **kw)
                            b = _run(xf, H, C, L, 7, fused=True, **kw)
                            self.assertEqual(a[1], 0)
                            self.assertTrue(_same(a, b), (nt, loc_fn, sparse, maxiter, nm))

    def test_masked_obs_skip_uninformative(self):
        # observations with neg_log = 0 (exactly uniform weights): skipped (default) or processed as before
        class Masked:
            def __init__(self, mask):
                self.mask = mask
            def neg_log(self, y, hx):
                d = 0.5 * (y - hx)**2
                d[self.mask] = 0.0
                return d
        for nt in THREADS:
            numba.set_num_threads(nt)
            for loc_fn, roi in (('gauss', 0.005), ('gc', 0.1)):
                for sparse in (False, True):
                    for skip in (True, False):
                        for mask_kind in ('some', 'all'):
                            xf, H, C, _ = _setup(seed=13, roi=roi, loc_fn=loc_fn)
                            mask = np.zeros(len(H), bool)
                            if mask_kind == 'some':
                                mask[1::3] = True
                            else:
                                mask[:] = True
                            L = Masked(mask)
                            kw = dict(maxiter=3, sparse=sparse, use_numba=True, skip_uninformative=skip)
                            a = _run(xf, H, C, L, 4, **kw)
                            b = _run(xf, H, C, L, 4, fused=True, **kw)
                            self.assertEqual(a[1], 0)
                            self.assertTrue(_same(a, b), (nt, loc_fn, sparse, skip, mask_kind))
                            if skip:
                                self.assertTrue(all(np.all(np.isnan(u[mask])) for u in b[3]['uniq']))
        # KDDM after a pass whose observations are all uninformative (skipped: no KDDM in either path)
        xf, H, C, _ = _setup(seed=2)
        L = Masked(np.ones(len(H), bool))
        outs = []
        for fused in (False, True):
            outs.append(dap.DA.lpf_update(xf, H @ xf, H @ xf[:, :1], H, C, 12.0, 0.0, 1, 1, 0, np.zeros(len(H)), L,
                                          rng=np.random.default_rng(0), use_numba=True, fused=fused)[0])
        self.assertLessEqual(_rel(outs[0], outs[1]), UPDATE_TOL)

    def test_kddm_abs_floors_and_merge_fallback(self):
        xf, H, C, L = _setup(seed=4)
        for kw in (dict(kddm_flag=1), dict(abs_floors=True), dict(merge_flag=1), dict(merge_flag=1, sparse=True)):
            kd = kw.pop('kddm_flag', 0)
            outs = []
            for fused in (False, True):
                r = np.random.default_rng(3)
                xa, e = dap.DA.lpf_update(xf, H @ xf, H @ xf[:, :1] + 1.0, H, C, 12.0, 0.0, 2, kd, 0,
                                          np.zeros(len(H)), dap.OBS_ERRORS.get_likelihood(0, {'mu': 0, 'sigma': 1}),
                                          rng=r, use_numba=True, fused=fused, **kw)
                outs.append((xa, r.random()))
            self.assertTrue(_rel(outs[0][0], outs[1][0]) <= UPDATE_TOL and outs[0][1] == outs[1][1], kw)

    def test_gc_sparse_agrees_with_dense(self):
        # GC rows are exactly zero beyond 2c: the sparse pass skips them; the dense pass re-maps them toward their
        # current weighted moments, so posterior means and variances agree (as for the Gaussian, tests/test_lpf_ext).
        # With 4 moments the dense re-maps also change the higher moments of those rows, so after a first tempering
        # pass the next passes start from different particles; with 2 moments the re-map is the identity.
        for maxiter, nm in ((1, 4), (1, 2), (3, 2)):
            xf, H, C, L = _setup(seed=5, roi=0.06, loc_fn='gc')
            self.assertTrue(np.any(C == 0))
            a = _run(xf, H, C, L, 2, maxiter=maxiter, n_moments=nm, use_numba=True, fused=True)[0]
            b = _run(xf, H, C, L, 2, maxiter=maxiter, n_moments=nm, use_numba=True, fused=True, sparse=True)[0]
            self.assertTrue(np.allclose(a.mean(1), b.mean(1), rtol=1e-8, atol=1e-9), (maxiter, nm))
            self.assertTrue(np.allclose(a.var(1), b.var(1), rtol=1e-6, atol=1e-10), (maxiter, nm))


class TestFusedCycled(unittest.TestCase):
    def _cycle(self, base, **kw):
        out = []
        for opts in (dict(use_numba=True), dict(use_numba=True, fused=True)):
            p = dict(base); p.update(opts); p.update(kw)
            e = dap.Expt('f', p)
            self.assertEqual(dap.runDA(e), 'completed')
            out.append((e.rmse.copy(), e.x_ensmean.copy(), e.spread.copy()))
        return out

    def test_l96(self):
        base = dict(model_flag=1, expt_flag=1, Ne=20, T=6, seed=11, obf=2, roi=0.005, numPool=2)
        for h_flag in (0, 1):
            for maxiter in (1, 3):
                for loc_fn, roi in (('gauss', 0.005), ('gc', 0.1)):
                    a, b = self._cycle(base, h_flag=h_flag, maxiter=maxiter, loc_fn=loc_fn, roi=roi)
                    for u, v in zip(a, b):
                        self.assertLessEqual(_rel(u, v), CYCLE_TOL, (h_flag, maxiter, loc_fn))

    @unittest.skipUnless(HAVE_JAX, 'jax / pyqg-jax not installed')
    def test_qg(self):
        base = dict(model_flag=3, model_params={'qg_nx': 16, 'qg_spinup': 200}, h_flag=3, Ne=10, T=3, seed=3,
                    obf_x=2, obf_y=2, roi_x=100e3, roi_y=100e3, expt_flag=1,
                    true_obs_err_params={'mu': 0, 'sigma': 0.5}, assumed_obs_err_params={'mu': 0, 'sigma': 0.5})
        for loc_fn, sparse in (('gauss', False), ('gc', True)):
            a, b = self._cycle(base, loc_fn=loc_fn, sparse=sparse)
            for u, v in zip(a, b):
                self.assertLessEqual(_rel(u, v), CYCLE_TOL, (loc_fn, sparse))


if __name__ == "__main__":
    unittest.main()
