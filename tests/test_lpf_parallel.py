"""Parallel (prange) LPF kernels, the in-place sparse row merge, numba resampling and the opt-in
fast_sparse pass (2026-12-09). The exact kernels must equal the serial ones bit for bit; fast_sparse must agree with
the numpy sparse pass to rounding. Run with NUMBA_NUM_THREADS > 1 to exercise the threaded paths."""
import sys
import unittest

import numpy as np

sys.path.insert(0, "src")
from DAPyr import DA, MISC  # noqa: E402


def _inputs(seed=0, Nv=300, Ne=100, Ny=60):
    rng = np.random.default_rng(seed)
    C = np.where(rng.random((Ny, Nv)) < 0.15, rng.uniform(0.2, 1, (Ny, Nv)), 0.0)
    wo = rng.dirichlet(np.ones(Ne) * 0.5, Ny)
    zo = rng.standard_normal((Nv, Ne))
    beta = rng.uniform(0.05, 1, Nv)
    return rng, C, wo, zo, beta


class TestExactKernels(unittest.TestCase):
    def test_merge_and_weights_bit_identical(self):
        rng = np.random.default_rng(0); Nv, Ne = 400, 100
        x, xs, xo = (rng.standard_normal((Nv, Ne)) for _ in range(3))
        loc = rng.uniform(0, 1, Nv); xm = rng.standard_normal(Nv) * .1; va = rng.uniform(.5, 1.5, Nv)
        w = rng.dirichlet(np.ones(Ne), Nv)
        for nmom in (2, 3, 4):
            self.assertTrue(np.array_equal(MISC.pf_merge_cf_nb(x, xs, loc, xm, va, w, xo, nmom),
                                           MISC.pf_merge_cf_nbp(x, xs, loc, xm, va, w, xo, nmom)))
        lw0 = rng.uniform(0, 3, (Nv, Ne)); term = rng.uniform(-1, 1, (Nv, Ne)); beta = rng.uniform(.1, 1, Nv)
        l1, l2 = lw0.copy(), lw0.copy()
        o1, o2 = MISC.lpf_obs_weights_nb(l1, term, beta, xo), MISC.lpf_obs_weights_nbp(l2, term, beta, xo)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(o1, o2)) and np.array_equal(l1, l2))

    def test_row_merge_equals_copy_merge(self):
        _, C, wo, zo, beta = _inputs()
        i = 3; r = np.flatnonzero(C[i] > 0); Ne = zo.shape[1]
        om = np.random.default_rng(2).dirichlet(np.ones(Ne), len(r)); zr = zo[r]
        zm = (om * zr).sum(1); zv = (om * (zr - zm[:, None])**2).sum(1) / (1 - (om**2).sum(1))
        ind = MISC.systematic_sampling(om[0], np.random.default_rng(0)); loc = C[i, r] * beta[r]
        z1 = zo + 0.1; z2 = z1.copy()
        z1[r] = MISC.pf_merge_cf_nb(z1[r], zr[:, ind], loc, zm, zv, om, zr, 4)
        MISC.pf_merge_cf_rows_nbp(z2, zo, r, ind, loc, zm, zv, om, 4)
        self.assertTrue(np.array_equal(z1, z2))

    def test_systematic_sampling_nb_same_draws(self):
        for t in range(500):
            g = np.random.default_rng(t); w = g.dirichlet(np.ones(80) * g.uniform(0.05, 3))
            r1, r2 = np.random.default_rng(t + 7), np.random.default_rng(t + 7)
            self.assertTrue(np.array_equal(MISC.systematic_sampling(w, r1), MISC.systematic_sampling_nb(w, r2)))
            self.assertEqual(r1.random(), r2.random())


class TestFastSparse(unittest.TestCase):
    def test_kernel_matches_numpy(self):
        rng, C, wo, zo, beta = _inputs(1); Ne = zo.shape[1]; eps = 1e-12
        i = 3; r = np.flatnonzero(C[i] > 0); term = np.log(np.outer(C[i, r], Ne * wo[i] - 1) + 1 + eps)
        lw0 = rng.uniform(0, 2, (zo.shape[0], Ne)); l1, l2 = lw0.copy(), lw0.copy()
        l1[r] -= term; l1[r] -= np.min(l1[r], axis=1, keepdims=True)
        om = np.exp(-l1[r] * beta[r, None]); om /= om.sum(1, keepdims=True); zr = zo[r]; zm = (om * zr).sum(1)
        zv = (om * (zr - zm[:, None])**2).sum(1) / (1 - (om**2).sum(1))
        o2, m2, v2 = MISC.lpf_sparse_obs_nb(l2, r, C[i, r], wo[i], eps, beta, zo)
        for a, b in ((l1, l2), (om, o2), (zm, m2), (zv, v2)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

    def test_sparse_pass_agrees(self):
        rng, C, wo, zo, beta = _inputs(1); Nv, Ne = zo.shape; Ny = C.shape[0]
        iy1 = np.sort(rng.choice(Nv, Ny, replace=False))
        out = []
        for fast in (False, True):
            res = np.ones(Nv)
            out.append(DA._lpf_sparse_pass(zo.copy(), C, wo, Ne, Ny, Nv, 1e-12, 0.5 * Ne, res, MISC.get_reg, iy1, 0.98,
                                           np.random.default_rng(5), 0, 4, 2, True, None, fast=fast))
        self.assertTrue(out[0][4] and out[1][4])
        np.testing.assert_array_equal(out[0][1], out[1][1])                     # tempering coefficients
        np.testing.assert_allclose(out[0][0], out[1][0], rtol=0, atol=1e-10)    # updated particles


if __name__ == "__main__":
    unittest.main()
