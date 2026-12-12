'''QG off-grid wind observations (OffGridWindOperator, localization from station positions).'''
import sys
import unittest
sys.path.insert(0, "src")
import numpy as np
import DAPyr as dap
from DAPyr import QG

MP = {'qg_nx': 16, 'qg_ny': 8, 'qg_L': 4e6, 'qg_W': 2e6, 'qg_rd': 3e5, 'qg_U1': 10.0, 'qg_U2': 2.0,
      'qg_beta': 1.5e-11, 'qg_rek': 4e-6, 'qg_delta': 1.5, 'qg_H1': 6000.0}


class TestOffGrid(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.qg = QG.QGModel(MP, 600.0)
        rng = np.random.default_rng(3)
        _, X = cls.qg.init_condition(rng, 4)
        cls.X, _ = cls.qg.forecast(X * 1e3, 50)      # non-trivial, multi-scale fields

    def test_on_grid_reproduces_wind_operator(self):
        qg = self.qg
        layers = (0, 1)
        pts = QG.obs_points(qg.shape, layers, 3, 2)
        k, j, i = np.unravel_index(pts, qg.shape)
        pos = np.column_stack([k, i * qg.dx, j * qg.dy]).astype(float)
        for bg in (True, False):
            ref = qg.wind_operator(pts, ('u', 'v'), bg)(self.X)
            new = qg.wind_operator_xy(pos, ('u', 'v'), bg)(self.X)
            scale = np.abs(ref).max()
            np.testing.assert_allclose(new, ref, rtol=0, atol=1e-12 * scale)

    def test_linear_and_between_grid_points(self):
        qg = self.qg
        pos = np.array([[0, 0.37 * qg.dx, 1.61 * qg.dy], [1, 7.5 * qg.dx, 3.25 * qg.dy]])
        op = qg.wind_operator_xy(pos, ('u', 'v'), False)
        a, b = self.X[:, 0], self.X[:, 1]
        np.testing.assert_allclose(op(2 * a - 3 * b), 2 * op(a) - 3 * op(b), rtol=1e-10, atol=1e-10 * np.abs(op(a)).max())
        # midway values lie within the range of the surrounding field (band-limited smooth field)
        full = qg.wind_operator(np.arange(qg.Nx), ('u',), False)(a).reshape(qg.shape)
        self.assertTrue(np.abs(op(a)[0]) <= np.abs(full[0]).max() * 1.5)

    def test_localization_rows_on_grid(self):
        qg = self.qg
        pts = QG.obs_points(qg.shape, (0, 1), 3, 2)
        k, j, i = np.unravel_index(pts, qg.shape)
        pos = np.column_stack([k, i * qg.dx, j * qg.dy]).astype(float)
        for fn in ('gc', 'gauss'):
            ref = QG.localization_rows(pts, qg.shape, 1e6, 8e5, 5000.0, qg.dx, qg.dy, qg.dz, fn)
            new = QG.localization_rows_xy(pos, qg.shape, 1e6, 8e5, 5000.0, qg.dx, qg.dy, qg.dz, fn)
            np.testing.assert_allclose(new, ref, rtol=0, atol=1e-14)
            obs = QG.localization_obs_xy(pos, qg.shape, 1e6, 8e5, 5000.0, qg.dx, qg.dy, qg.dz, fn)
            np.testing.assert_allclose(obs, ref[:, pts], rtol=0, atol=1e-14)

    def test_expt_off_grid_matches_on_grid(self):
        '''An Expt with stations placed on the obf grid points gives the same obs operator and localization.'''
        base = dict(model_flag=3, model_params=dict(MP, qg_spinup=10), dt=600.0, h_flag=3, Ne=4, T=3, tau=5, seed=1,
                    obf_x=4, obf_y=2, roi_x=1e6, roi_y=8e5, roi_z=5000.0, loc_fn='gc', expt_flag=0,
                    true_obs_err_params={'mu': 0, 'sigma': 1.0}, assumed_obs_err_params={'mu': 0, 'sigma': 1.0})
        e1 = dap.Expt('a', base)
        qg = e1.getParam('rhs')
        pts = QG.obs_points(qg.shape, (0,), 4, 2)
        _, j, i = np.unravel_index(pts, qg.shape)
        xy = np.column_stack([i * qg.dx, j * qg.dy]).astype(float)
        e2 = dap.Expt('b', dict(base, obs_xy=xy))
        np.testing.assert_allclose(e2.getParam('C'), e1.getParam('C'), rtol=0, atol=1e-14)
        np.testing.assert_allclose(e2.obsParams['C_obs'], e1.getParam('C') @ e1.getParam('H').T, rtol=0, atol=1e-14)
        x = e1.getStates()[1]
        h1, h2 = dap._make_obs_operator(e1)(x), dap._make_obs_operator(e2)(x)
        np.testing.assert_allclose(h2, h1, rtol=0, atol=1e-12 * np.abs(h1).max())


if __name__ == '__main__':
    unittest.main()
