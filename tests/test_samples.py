'''The sample parameter files in samples/ load into experiments with the intended settings.'''
import os
import re
import sys
import tempfile
import unittest
sys.path.insert(0, "src")
import numpy as np
import DAPyr as dap

SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'samples')
try:
    import pyqg_jax  # noqa: F401
    HAVE_QG = True
except ImportError:
    HAVE_QG = False


def _load(name, **override):
    '''Load a sample file; override replaces "key = value" lines (keeps the QG tests short: loading spins up).'''
    text = open(os.path.join(SAMPLES, name)).read()
    for k, v in override.items():
        text, n = re.subn(rf'^{k} *=[^#\n]*', f'{k} = {v} ', text, flags=re.M)
        assert n == 1, k
    with tempfile.NamedTemporaryFile('w', suffix='.params', delete=False) as f:
        f.write(text)
    try:
        return dap.loadParamFile(f.name)
    finally:
        os.remove(f.name)


class TestSamples(unittest.TestCase):

    def test_lorenz_samples_load(self):
        for name, flag in (('L96_basic.params', 1), ('L05_basic.params', 2)):
            self.assertEqual(_load(name).getParam('model_flag'), flag)

    @unittest.skipUnless(HAVE_QG, 'pyqg-jax not installed')
    def test_qg_jl3(self):
        e = _load('QG_jl3.params', T=3, Ne=4, qg_spinup=10)
        self.assertEqual((e.getParam('model_flag'), e.getParam('h_flag')), (3, 3))
        self.assertEqual(e.getParam('rhs').shape, (2, 20, 80))
        self.assertEqual(e.getParam('dt') * e.getParam('tau'), 86400)
        self.assertEqual((e.getParam('qg_U1'), e.getParam('qg_U2')), (35.0, 15.0))
        self.assertEqual((e.getParam('loc_fn'), e.getParam('roi_x')), ('gc', 6.0e6))
        self.assertEqual(e.getParam('Ny'), 2 * 2 * (80 // 8) * (20 // 4))   # u, v x 2 layers x grid points
        xy = np.loadtxt(os.path.join(SAMPLES, 'QG_jl3_stations.txt'))[:, 1:]   # the 50-station network as obs_xy
        self.assertEqual(xy.shape, (50, 2))
        self.assertTrue(np.all((xy >= 0) & (xy < [4.0e7, 1.0e7])))
        e.modExpt({'obs_xy': xy}, reqUpdate=True)
        self.assertEqual(e.getParam('Ny'), 200)

    @unittest.skipUnless(HAVE_QG, 'pyqg-jax not installed')
    def test_qg_jl3_nature(self):
        e = _load('QG_jl3_nature.params', T=2, qg_spinup=10)
        self.assertEqual(e.getParam('rhs').shape, (2, 40, 160))
        self.assertEqual(e.getParam('dt') * e.getParam('tau'), 86400)
        self.assertEqual(e.getParam('expt_flag'), 2)


if __name__ == '__main__':
    unittest.main()
