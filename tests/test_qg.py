import sys
import copy
import tempfile
import unittest
sys.path.append("src")
import numpy as np
import DAPyr as dap
from DAPyr import QG

try:
      import jax  # noqa: F401
      import pyqg_jax  # noqa: F401
      HAVE_JAX = True
except ImportError:
      HAVE_JAX = False

NX = 16
SMALL = {'qg_nx': NX, 'qg_spinup': 200}


def make_expt(name='qg', **kw):
      params = dict(model_flag=3, model_params=dict(SMALL), h_flag=3, Ne=4, T=2, seed=3,
                    obf_x=2, obf_y=2, roi_x=100e3, roi_y=100e3, expt_flag=2,
                    true_obs_err_params={'mu': 0, 'sigma': 0.01},
                    assumed_obs_err_params={'mu': 0, 'sigma': 0.01})
      params.update(kw)
      return dap.Expt(name, params)


def wind_numpy(q, L, rd, delta, U1, U2, include_background=True):
      '''Independent u, v from two-layer PV q (nz, ny, nx): pyqg inversion, u = -psi_y, v = psi_x.'''
      nz, ny, nx = q.shape
      qh = np.fft.rfft2(q, axes=(-2, -1))
      k = 2*np.pi/L*np.fft.rfftfreq(nx, 1/nx)[None, :]
      l = 2*np.pi/L*np.fft.fftfreq(ny, 1/ny)[:, None]
      k2 = k**2 + l**2
      F1 = rd**-2/(1 + delta)
      F2 = delta*F1
      a11, a12, a21, a22 = -(k2 + F1), F1*np.ones_like(k2), F2*np.ones_like(k2), -(k2 + F2)
      det = a11*a22 - a12*a21
      det[0, 0] = 1.0
      p1 = (a22*qh[0] - a12*qh[1])/det
      p2 = (-a21*qh[0] + a11*qh[1])/det
      ph = np.stack([p1, p2])
      ph[:, 0, 0] = 0
      u = np.fft.irfft2(-1j*l*ph, s=(ny, nx), axes=(-2, -1))
      v = np.fft.irfft2(1j*k*ph, s=(ny, nx), axes=(-2, -1))
      if include_background:
            u = u + np.array([U1, U2])[:, None, None]
      return u, v


class TestQGLocalization(unittest.TestCase):
      '''numpy-only parts (run without jax)'''

      def test_rows_match_kron(self):
            # source-code construction: kron(B_z, B_h), periodic Gaussian in x and y
            nz, ny, nx = 2, 6, 6
            dx = dy = 10.0
            dz = 30.0
            sx, sy, sz = 12.0, 12.0, 25.0
            xd = dx*np.minimum(np.arange(nx), nx - np.arange(nx))
            yd = dy*np.minimum(np.arange(ny), ny - np.arange(ny))
            kern = np.exp(-0.5*((yd[:, None]/sy)**2 + (xd[None, :]/sx)**2))
            Bh = np.array([np.roll(kern, (j, i), axis=(0, 1)).ravel() for j in range(ny) for i in range(nx)])
            Bz = np.exp(-0.5*(dz*np.abs(np.arange(nz)[:, None] - np.arange(nz)[None, :])/sz)**2)
            B = np.kron(Bz, Bh)
            pts = QG.obs_points((nz, ny, nx), (0, 1), 2, 3)
            rows = QG.localization_rows(pts, (nz, ny, nx), sx, sy, sz, dx, dy, dz)
            np.testing.assert_allclose(rows, B[pts], rtol=1e-13, atol=0)

      def test_obs_points(self):
            pts = QG.obs_points((2, 4, 4), (1,), 2, 2)
            self.assertEqual(pts.tolist(), [16, 18, 24, 26])


@unittest.skipUnless(HAVE_JAX, 'jax / pyqg-jax not installed')
class TestQGModel(unittest.TestCase):

      @classmethod
      def setUpClass(cls):
            cls.expt = make_expt()

      def test_spinup_and_forecast_finite(self):
            e = self.expt
            self.assertEqual(e.getParam('status'), 'init')
            self.assertEqual(e.getParam('Nx'), 2*NX*NX)
            xf0, xt, Y = e.getStates()
            for arr in (xf0, xt, Y):
                  self.assertTrue(np.all(np.isfinite(arr)))
            qg = e.getParam('rhs')
            xf, errs = qg.forecast(xf0, 20)
            self.assertTrue(np.all(np.isfinite(xf)))
            self.assertFalse(np.any(errs))
            self.assertGreater(np.std(xt), 0)

      def test_forecast_restarts_and_members_independent(self):
            # Each call starts a fresh AB3 history: results depend on x only, and a member's
            # forecast does not depend on the rest of the ensemble.
            qg = self.expt.getParam('rhs')
            xf0 = self.expt.getParam('xf_0')
            a, _ = qg.forecast(xf0, 5)
            b, _ = qg.forecast(xf0[:, 2], 5)
            c, _ = qg.forecast(xf0, 5, chunk=2)
            np.testing.assert_allclose(a[:, 2], b, rtol=1e-12, atol=1e-20)
            np.testing.assert_array_equal(a, c)
            # Fresh AB3 history at each call: the first step is forward Euler (plus the model filter),
            # so two 1-step forecasts = two Euler steps, while one 2-step forecast uses AB2 on step 2.
            def euler(x):
                  s = qg._template.update(q=jax.numpy.asarray(x.reshape(qg.shape)))
                  upd = qg.base_model.get_updates(s)
                  s1 = qg.base_model.postprocess_state(s.update(qh=s.qh + qg.dt*upd.qh))
                  return np.asarray(s1.q).ravel()
            x0 = xf0[:, 0]
            one, _ = qg.forecast(x0, 1)
            np.testing.assert_allclose(one, euler(x0), rtol=1e-10, atol=1e-12*np.max(np.abs(x0)))
            two_restart, _ = qg.forecast(one, 1)
            np.testing.assert_allclose(two_restart, euler(euler(x0)), rtol=1e-10, atol=1e-12*np.max(np.abs(x0)))
            two, _ = qg.forecast(x0, 2)
            self.assertFalse(np.allclose(two, two_restart, rtol=1e-12, atol=0))

      def test_wind_matches_numpy(self):
            e = self.expt
            xt = e.getParam('xt')[:, 1]
            qg = e.getParam('rhs')
            h = dap._make_obs_operator(e)
            hx = h(xt)
            p = qg.params
            u, v = wind_numpy(xt.reshape(qg.shape), p['L'], p['rd'], p['delta'], p['U1'], p['U2'])
            pts = QG.obs_points(qg.shape, e.getParam('obs_layers'), e.getParam('obf_x'), e.getParam('obf_y'))
            ref = np.concatenate([u.ravel()[pts], v.ravel()[pts]])
            self.assertEqual(hx.shape, (e.getParam('Ny'),))
            np.testing.assert_allclose(hx, ref, rtol=1e-9, atol=1e-9*np.max(np.abs(ref)))
            # H rows locate each ob at its grid point (u block then v block)
            H = e.getParam('H')
            np.testing.assert_array_equal(np.argmax(H, axis=1), np.tile(pts, 2))

      def test_wind_linear(self):
            e = self.expt
            qg = e.getParam('rhs')
            xf0 = e.getParam('xf_0')
            pts = QG.obs_points(qg.shape, (0, 1), 2, 2)
            h0 = qg.wind_operator(pts, ('u', 'v'), include_background=False)
            x1, x2 = xf0[:, 0], xf0[:, 1]
            lhs = h0(2.0*x1 - 0.5*x2)
            rhs = 2.0*h0(x1) - 0.5*h0(x2)
            np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-12*np.max(np.abs(rhs)))
            # with the background flow, h(x) - h(0) is linear; h(0) is U on u, 0 on v
            hb = qg.wind_operator(pts, ('u', 'v'), include_background=True)
            np.testing.assert_allclose(hb(x1) - hb(np.zeros_like(x1)), h0(x1), rtol=1e-12, atol=1e-15)
            n = len(pts)
            ubg = np.where(pts < np.prod(qg.shape[1:]), qg.params['U1'], qg.params['U2'])
            np.testing.assert_allclose(hb(np.zeros_like(x1)), np.concatenate([ubg, np.zeros(n)]), atol=1e-15)
            # ensemble call = column-wise calls
            np.testing.assert_allclose(hb(xf0)[:, 1], hb(x2), rtol=1e-12, atol=1e-15)

      def test_seed_changes_ics(self):
            # Expt seeds rng = default_rng(seed), which draws the jax key of the initial fields
            qg = self.expt.getParam('rhs')
            xt3, xf3 = qg.init_condition(np.random.default_rng(3), 4)
            xt3b, xf3b = qg.init_condition(np.random.default_rng(3), 4)
            xt4, xf4 = qg.init_condition(np.random.default_rng(4), 4)
            np.testing.assert_array_equal(xt3, xt3b)
            np.testing.assert_array_equal(xf3, xf3b)
            self.assertFalse(np.allclose(xt3, xt4))
            self.assertFalse(np.allclose(xf3, xf4))
            # truth and members are different draws
            self.assertFalse(np.any([np.allclose(xf3[:, n], xt3) for n in range(4)]))
            self.assertFalse(np.allclose(xf3[:, 0], xf3[:, 1]))
            # and the spun-up experiment states follow from them
            xf0 = self.expt.getParam('xf_0')
            np.testing.assert_allclose(qg.forecast(xf3, SMALL['qg_spinup'])[0], xf0, rtol=1e-12, atol=0)

      def test_localization_rows(self):
            e = self.expt
            qg = e.getParam('rhs')
            C, H = e.getParam('C'), e.getParam('H')
            self.assertEqual(C.shape, H.shape)
            np.testing.assert_allclose(np.sum(C*H, axis=1), 1.0)  # rho = 1 at the ob's own grid point
            pts = np.argmax(H, axis=1)
            ref = QG.localization_rows(pts, qg.shape, 100e3, 100e3, e.getParam('roi_z'), qg.dx, qg.dy, qg.dz)
            np.testing.assert_array_equal(C, ref)

      def test_cycled_lpf_and_ensrf(self):
            e = dap.copyExpt(self.expt)
            for flag in (1, 0):
                  e.basicParams['expt_flag'] = flag
                  e.obsParams['maxiter'] = 2
                  self.assertEqual(dap.runDA(e), 'completed')
                  self.assertTrue(np.all(np.isfinite(e.rmse)))
                  self.assertTrue(np.all(np.isfinite(e.spread)))

      def test_lpf_numba_matches_numpy(self):
            # One tempered LPF update (rehx recomputes the winds between passes): numba kernels vs numpy
            e = self.expt
            xf = e.getParam('xf_0')
            Y, H, C = e.getParam('Y')[:, 0], e.getParam('H'), e.getParam('C')
            h = dap._make_obs_operator(e)
            L = dap.OBS_ERRORS.get_likelihood(0, {'mu': 0, 'sigma': 0.01})
            qc = np.zeros(len(Y))
            rehx = lambda xx: (np.arange(len(Y)), h(xx))
            out = []
            for use_numba in (False, True):
                  xa, flag = dap.DA.lpf_update(xf, h(xf), Y, H, C, 0.4*xf.shape[1], 0.0, 3, 0, 0, qc, L,
                                               rng=np.random.default_rng(5), rehx=rehx, use_numba=use_numba)
                  self.assertEqual(flag, 0)
                  out.append(xa)
            self.assertTrue(np.all(np.isfinite(out[0])))
            self.assertGreater(np.max(np.abs(out[0] - xf)), 0)
            np.testing.assert_allclose(out[1], out[0], rtol=1e-9, atol=1e-9*np.max(np.abs(xf)))

      def test_copy_and_save(self):
            e = self.expt
            e2 = dap.copyExpt(e)
            self.assertTrue(e == e2)
            self.assertIsInstance(e2.getParam('rhs'), QG.QGModel)
            with tempfile.TemporaryDirectory() as d:
                  e.saveExpt(d)
                  e3 = dap.loadExpt(f'{d}/qg.expt')
            self.assertTrue(e == e3)
            np.testing.assert_array_equal(e3.getParam('xt'), e.getParam('xt'))


if __name__ == '__main__':
      unittest.main()
