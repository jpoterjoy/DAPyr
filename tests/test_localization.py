'''Gaspari-Cohn localization (loc_fn = 'gc'): the GC function, the 1-D periodic and QG builders, and the default
Gaussian builders unchanged.'''
import sys
import unittest
sys.path.insert(0, "src")
import numpy as np
import DAPyr as dap
from DAPyr import MISC, QG


def gc_dart(z, c):
    '''DART cov_cutoff_mod comp_cov_factor (Gaspari-Cohn), scalar, as written in DART.'''
    z = abs(z)
    if z >= 2 * c:
        return 0.0
    r = z / c
    if z <= c:
        return (((-0.25 * r + 0.5) * r + 0.625) * r - 5.0 / 3.0) * r**2 + 1.0
    return ((((r / 12.0 - 0.5) * r + 0.625) * r + 5.0 / 3.0) * r - 5.0) * r + 4.0 - 2.0 / (3.0 * r)


class TestGC(unittest.TestCase):

    def test_values(self):
        c = 2.5
        g = lambda r: MISC.gaspari_cohn(np.array([r * c]), c)[0]
        self.assertEqual(g(0.0), 1.0)
        self.assertAlmostEqual(g(0.5), 263 / 384, places=15)
        self.assertAlmostEqual(g(1.0), 5 / 24, places=15)
        self.assertAlmostEqual(g(1.5), 19 / 1152, places=15)
        for r in (2.0, 2.0 + 1e-12, 3.0, 100.0):
            self.assertEqual(g(r), 0.0)
        self.assertEqual(g(-0.5), g(0.5))

    def test_matches_dart_and_continuous(self):
        c = 0.37
        z = np.linspace(-1, 1, 20001)
        g = MISC.gaspari_cohn(z, c)
        ref = np.array([gc_dart(v, c) for v in z])
        np.testing.assert_allclose(g, ref, rtol=0, atol=1e-15)
        for r in (1.0, 2.0):                       # continuity at the joins
            lo, hi = MISC.gaspari_cohn(np.array([r * c * (1 - 1e-9), r * c * (1 + 1e-9)]), c)
            self.assertLess(abs(lo - hi), 1e-8)
        zz = np.linspace(0, 2 * c, 5001)
        self.assertTrue(np.all(np.diff(MISC.gaspari_cohn(zz, c)) <= 1e-15))   # non-increasing on [0, 2c]
        self.assertTrue(np.all(MISC.gaspari_cohn(zz, c) >= 0))
        with self.assertRaises(ValueError):
            MISC.gaspari_cohn(z, 0.0)


class TestPeriodic(unittest.TestCase):

    def test_gauss_default_unchanged(self):
        # bit-identical to the builder before loc_fn existed (copied verbatim from ae26624)
        def old_create_periodic(sigma, m, dx):
            if m % 2 == 0:
                cx = m/2
                x = np.concatenate([np.arange(0, cx), np.arange(cx, 0, -1), np.arange(0, cx), np.arange(cx, 0, -1)])
            else:
                cx = np.floor(m/2)
                x = np.concatenate([np.arange(0, cx+1), np.arange(cx, 0, -1), np.arange(0, cx+1), np.arange(cx, 0, -1)])
            wlc = np.exp(-((dx*(x))**2)/(2*sigma*2))
            B = np.zeros((m, m))
            for i in range(m):
                B[i, :] = wlc[m - i:2*m - i]
            B = np.where(B < 0, 0, B)
            return B
        for m, roi in ((40, 0.005), (41, 0.01), (3, 0.005), (480, 0.001)):
            ref = old_create_periodic(roi, m, 1 / m)
            self.assertTrue(np.array_equal(MISC.create_periodic(roi, m, 1 / m), ref))
            self.assertTrue(np.array_equal(MISC.create_periodic(roi, m, 1 / m, 'gauss'), ref))

    def test_gc_matrix(self):
        m, c = 40, 0.1                           # half-width 4 points, support 8
        B = MISC.create_periodic(c, m, 1 / m, 'gc')
        d = np.abs(np.arange(m)[:, None] - np.arange(m)[None, :]); d = np.minimum(d, m - d)
        ref = np.array([[gc_dart(dd / m, c) for dd in row] for row in d])
        np.testing.assert_allclose(B, ref, rtol=0, atol=1e-15)
        self.assertTrue(np.all(np.diag(B) == 1.0))
        self.assertTrue(np.all(B[d >= 8] == 0.0) and np.all(B[d < 8] > 0))
        with self.assertRaises(ValueError):
            MISC.create_periodic(c, m, 1 / m, 'gaussian')

    def test_expt_loc_fn(self):
        e = dap.Expt('gc', {'model_flag': 1, 'Ne': 10, 'T': 3, 'seed': 1, 'loc_fn': 'gc', 'roi': 0.1, 'obf': 2})
        H = e.getParam('H')
        np.testing.assert_array_equal(e.getParam('C'), H @ MISC.create_periodic(0.1, 40, 1 / 40, 'gc'))
        e2 = dap.Expt('g', {'model_flag': 1, 'Ne': 10, 'T': 3, 'seed': 1, 'roi': 0.005, 'obf': 2})
        self.assertEqual(e2.getParam('loc_fn'), 'gauss')
        np.testing.assert_array_equal(e2.getParam('C'), H @ MISC.create_periodic(0.005, 40, 1 / 40))


class TestQGGC(unittest.TestCase):

    def test_rows_brute_force(self):
        nz, ny, nx = 2, 7, 6
        dx, dy, dz = 10.0, 12.0, 30.0
        rx, ry, rz = 15.0, 20.0, 25.0
        pts = np.array([0, 5, 17, 41, 60, 83])
        rows = QG.localization_rows(pts, (nz, ny, nx), rx, ry, rz, dx, dy, dz, 'gc')
        ref = np.zeros_like(rows)
        for a, p in enumerate(pts):
            k0, j0, i0 = np.unravel_index(p, (nz, ny, nx))
            for q in range(nz * ny * nx):
                k, j, i = np.unravel_index(q, (nz, ny, nx))
                ddx = dx * min(abs(i - i0), nx - abs(i - i0))
                ddy = dy * min(abs(j - j0), ny - abs(j - j0))
                ddz = dz * abs(k - k0)
                ref[a, q] = gc_dart(np.sqrt((ddx / rx)**2 + (ddy / ry)**2 + (ddz / rz)**2), 1.0)
        np.testing.assert_allclose(rows, ref, rtol=0, atol=1e-15)
        self.assertTrue(np.all(rows[np.arange(len(pts)), pts] == 1.0))
        self.assertTrue(np.any(rows == 0.0))
        g = QG.localization_rows(pts, (nz, ny, nx), rx, ry, rz, dx, dy, dz)
        self.assertTrue(np.array_equal(g, QG.localization_rows(pts, (nz, ny, nx), rx, ry, rz, dx, dy, dz, 'gauss')))


if __name__ == "__main__":
    unittest.main()
