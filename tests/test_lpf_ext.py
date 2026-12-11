'''Checks of the lpf_update extensions: sparse pass, numba kernels, diagnostics, multi-row observations (hx_obs),
h(x) recompute between tempering passes (rehx).
Model-free: random non-Gaussian ensembles on a periodic 1-D grid.'''
import sys
import unittest
sys.path.insert(0, "src")
import numpy as np
import DAPyr as dap


def _setup(Nx=40, Ne=30, seed=0, roi=0.1):
    rng = np.random.default_rng(seed)
    xf = rng.normal(size=(Nx, Ne)) + 0.3 * rng.standard_t(3, size=(Nx, Ne))
    obs = np.arange(0, Nx, 2)
    H = np.zeros((len(obs), Nx)); H[np.arange(len(obs)), obs] = 1.0
    C = dap.MISC.create_periodic(roi, Nx, 1 / Nx)[obs]
    L = dap.OBS_ERRORS.get_likelihood(0, {'mu': 0, 'sigma': 1})
    return rng, xf, obs, H, C, L


def _lpf(xf, hx, Y, H, C, L, maxiter=1, seed=1, **kw):
    Ne = xf.shape[1]
    return dap.DA.lpf_update(xf, hx, Y, H, C, 0.4 * Ne, 0.0, maxiter, 0, 0, np.zeros(len(Y)), L,
                             rng=np.random.default_rng(seed), **kw)


class TestSparse(unittest.TestCase):

    def test_rho_one_equals_dense(self):
        # no localization: both paths are the bootstrap PF
        for maxiter in (1, 4):
            rng, xf, obs, H, C, L = _setup(seed=3)
            C1 = np.ones_like(C)
            Y = H @ xf[:, :1] + 1.0
            a, ea = _lpf(xf, H @ xf, Y, H, C1, L, maxiter=maxiter)
            b, eb = _lpf(xf, H @ xf, Y, H, C1, L, maxiter=maxiter, sparse=True)
            self.assertEqual(ea, 0); self.assertEqual(eb, 0)
            self.assertTrue(np.allclose(a, b, rtol=1e-10, atol=1e-12))

    def test_localized_moments_agree_with_dense(self):
        # with localization the dense pass re-maps rho = 0 rows at every obs; moments still agree
        for maxiter in (1, 4):
            rng, xf, obs, H, C, L = _setup(seed=5, roi=0.05)
            Y = H @ xf[:, :1] + 1.0
            a, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=maxiter)
            b, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=maxiter, sparse=True)
            self.assertTrue(np.allclose(a.mean(1), b.mean(1), rtol=1e-8, atol=1e-9))
            self.assertTrue(np.allclose(a.var(1), b.var(1), rtol=1e-6, atol=1e-10))


class TestNumba(unittest.TestCase):

    def test_numba_matches_numpy(self):
        for sparse in (False, True):
            for maxiter in (1, 4):
                rng, xf, obs, H, C, L = _setup(seed=7)
                Y = H @ xf[:, :1] + 1.0
                a, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=maxiter, sparse=sparse)
                b, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=maxiter, sparse=sparse, use_numba=True)
                # one pass: rounding only; tempered passes amplify rounding through the beta search
                self.assertLess(np.max(np.abs(a - b)), 1e-10 if maxiter == 1 else 1e-6, (sparse, maxiter))


class TestDiag(unittest.TestCase):

    def test_diag_does_not_change_result(self):
        for sparse in (False, True):
            rng, xf, obs, H, C, L = _setup(seed=9)
            Y = H @ xf[:, :1] + 1.5
            a, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=5, sparse=sparse)
            d = {}
            b, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=5, sparse=sparse, diag=d)
            self.assertTrue(np.array_equal(a, b))
            self.assertEqual(len(d['beta']), d['passes'])
            self.assertTrue(np.all(np.asarray(d['ess_temp']) >= np.asarray(d['ess_full']) - 1e-9))
            self.assertEqual(d['hx_final'].shape, (len(obs), xf.shape[1]))


class _TwoRowGauss:
    '''Gaussian likelihood from two obs-space rows per observation: mean row and a variance row.'''
    def neg_log(self, y, hx):
        m, v = hx[0::2], hx[1::2]
        return 0.5 * (y - m)**2 / v + 0.5 * np.log(v)


class TestHxObs(unittest.TestCase):

    def test_two_rows_per_obs(self):
        # a constant variance row (= 1) adds a row but no information: the state update equals the one-row update
        rng, xf, obs, H, C, L = _setup(seed=11)
        hx = H @ xf
        Y = hx[:, :1] + 1.0
        a, _ = _lpf(xf, hx, Y, H, C, L, maxiter=3)
        hx2 = np.empty((2 * len(obs), xf.shape[1])); hx2[0::2] = hx; hx2[1::2] = 1.0
        b, _ = _lpf(xf, hx2, Y, H, C, _TwoRowGauss(), maxiter=3, hx_obs=np.repeat(np.arange(len(obs)), 2))
        self.assertLess(np.max(np.abs(a - b)), 1e-10)


class TestRehx(unittest.TestCase):

    def test_single_pass_never_calls(self):
        rng, xf, obs, H, C, L = _setup()
        Y = H @ xf[:, :1] + 0.5
        calls = []
        def rh(x):
            calls.append(1)
            return np.arange(len(obs)), x[obs]
        a, _ = _lpf(xf, H @ xf, Y, H, C, L)
        b, _ = _lpf(xf, H @ xf, Y, H, C, L, rehx=rh)
        self.assertEqual(len(calls), 0)
        self.assertTrue(np.array_equal(a, b))

    def test_tempered_linear_is_nearly_noop(self):
        # grid-point obs: merged hx rows equal H(merged x) up to rounding, so recomputing them is (nearly) a no-op
        for sparse in (False, True):
            rng, xf, obs, H, C, L = _setup(seed=2)
            Y = H @ xf[:, :1] + 1.5
            calls = []
            def rh(x):
                calls.append(1)
                return np.arange(len(obs)), x[obs]
            dg = {}
            a, ea = _lpf(xf, H @ xf, Y, H, C, L, maxiter=5, seed=3, sparse=sparse)
            b, eb = _lpf(xf, H @ xf, Y, H, C, L, maxiter=5, seed=3, sparse=sparse, rehx=rh, diag=dg)
            self.assertEqual(ea, 0); self.assertEqual(eb, 0)
            self.assertGreater(dg['passes'], 1)
            self.assertEqual(len(calls), dg['passes'] - 1)
            self.assertLess(np.max(np.abs(a - b)), 1e-8)

    def test_tempered_nonlinear_uses_recomputed_rows(self):
        # h(x) = x^2 at the obs points: with recompute the result differs from stale merged rows
        rng, xf, obs, H, C, L = _setup(seed=4)
        hx = xf[obs] ** 2
        Y = hx[:, :1] + 2.0
        def rh(x):
            return np.arange(len(obs)), x[obs] ** 2
        a, ea = _lpf(xf, hx, Y, H, C, L, maxiter=5, seed=5)
        b, eb = _lpf(xf, hx, Y, H, C, L, maxiter=5, seed=5, rehx=rh)
        self.assertEqual(ea, 0); self.assertEqual(eb, 0)
        self.assertTrue(np.all(np.isfinite(b)))
        self.assertGreater(np.max(np.abs(a - b)), 1e-6)


if __name__ == '__main__':
    unittest.main()


class _MaskedGauss:
    '''Unit Gaussian likelihood with some observations masked (neg_log = 0: exactly uniform weights).'''
    def __init__(self, mask):
        self.mask = mask
    def neg_log(self, y, hx):
        d = 0.5 * (y - hx)**2
        d[self.mask] = 0.0
        return d


class TestUninformative(unittest.TestCase):

    def test_masked_obs_are_skipped(self):
        # masked obs draw no resampling indices and are never merged; all other obs are processed as before
        for sparse in (False, True):
            rng, xf, obs, H, C, L = _setup(seed=13)
            mask = np.zeros(len(obs), bool); mask[1::3] = True
            Y = H @ xf[:, :1] + 1.5
            d = {}
            a, _ = _lpf(xf, H @ xf, Y, H, C, _MaskedGauss(mask), maxiter=3, sparse=sparse, diag=d)
            self.assertTrue(np.all(np.isfinite(a)))
            for u in d['uniq']:
                self.assertTrue(np.all(np.isnan(u[mask])))
                self.assertTrue(np.any(np.isfinite(u[~mask])))
            d0 = {}
            b, _ = _lpf(xf, H @ xf, Y, H, C, _MaskedGauss(mask), maxiter=3, sparse=sparse, diag=d0,
                        skip_uninformative=False)
            self.assertTrue(any(np.any(np.isfinite(u[mask])) for u in d0['uniq']))   # old path resamples them

    def test_no_masked_obs_unchanged(self):
        # without uninformative obs the switch changes nothing
        for sparse in (False, True):
            rng, xf, obs, H, C, L = _setup(seed=14)
            Y = H @ xf[:, :1] + 1.0
            a, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=3, sparse=sparse)
            b, _ = _lpf(xf, H @ xf, Y, H, C, L, maxiter=3, sparse=sparse, skip_uninformative=False)
            self.assertTrue(np.array_equal(a, b))


class TestSelectionH(unittest.TestCase):

    def test_selection_h_matches_matmul(self):
        # a selection H (one 1 per row) takes the indexing path; result identical to passing C_pf @ H.T
        for sparse in (False, True):
            rng, xf, obs, H, C, L = _setup(seed=21)
            Cfull = dap.MISC.create_periodic(0.1, xf.shape[0], 1 / xf.shape[0])
            Y = H @ xf[:, :1] + 1.0
            a, _ = _lpf(xf, H @ xf, Y, H, Cfull[obs], L, maxiter=3, sparse=sparse)
            b, _ = _lpf(xf, H @ xf, Y, H, Cfull[obs], L, maxiter=3, sparse=sparse, C_obs=Cfull[obs] @ H.T)
            self.assertTrue(np.array_equal(a, b))

    def test_general_h_uses_matmul(self):
        rng, xf, obs, H, C, L = _setup(seed=22)
        H2 = 0.5 * H + 0.5 * np.roll(H, 1, axis=1)          # averaging operator: not a selection
        Y = H2 @ xf[:, :1] + 1.0
        a, _ = _lpf(xf, H2 @ xf, Y, H2, C, L, maxiter=2)
        b, _ = _lpf(xf, H2 @ xf, Y, H2, C, L, maxiter=2, C_obs=C @ H2.T)
        self.assertTrue(np.array_equal(a, b))
