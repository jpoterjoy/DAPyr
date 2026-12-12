'''Two-layer quasi-geostrophic (QG) model and QG observation operators (model_flag 3).

QG model and wind observation operator by Quentin Simmons and Leah White: originally brought into DAPyr by Quentin Simmons (his DAPyr branch for 4D-Var), adapted here from Leah White's DA_EnsembleExpansion (branch ref/DAPyr_QG, 7c0acb6).

The model is the two-layer QG model of pyqg-jax (QGModel with an AB3 stepper). The
state vector is the potential vorticity q of both layers, flattened in the
(layer, y, x) order of pyqg-jax: Nx = 2*ny*nx. Ensembles are advanced together by
a jitted, vmapped jax rollout. Every forecast starts from a fresh AB3 stepper state
(forward Euler first step, then AB2, then AB3), because the analysis replaces q and
the tendency history of the previous forecast no longer belongs to the state; the
model truth is generated the same way (perfect model).

jax and pyqg-jax are optional dependencies (pip install "DAPyr[qg]"). They are
imported only when a QG model or the wind operator is built; this module itself
imports without them. Building a QG model turns on jax 64-bit mode
(jax_enable_x64), which pyqg-jax needs.

Observations (h_flag in the experiment):
      0, 1, 2: q, q**2 or log|q| at grid points (rows of the linear operator H)
      3: horizontal wind (u and/or v, background flow U of each layer included by
         default) at grid points, computed from q by spectral inversion.
Observation points are every obf_x-th / obf_y-th grid point of the layers in
obs_layers, or (h_flag 3 with obs_xy set) stations at arbitrary horizontal positions,
where u and v are evaluated exactly from the model's Fourier series (OffGridWindOperator)
and localization distances are measured from the station positions. Localization is Gaussian in the periodic horizontal distance and the
vertical distance between layers (anisotropic, radii roi_x, roi_y, roi_z in m),
evaluated directly for the observation rows (no Nx x Nx matrix).
'''

import numpy as np

# Expt model_params keys -> pyqg_jax.qg_model.QGModel arguments
PARAM_KEYS = ('nx', 'ny', 'L', 'W', 'rek', 'filterfac', 'f', 'g', 'beta', 'rd', 'delta', 'H1', 'U1', 'U2')

DEFAULT_PARAMS = {'qg_nx': 64, 'qg_ny': None, 'qg_L': 1e6, 'qg_W': None,
                  'qg_rek': 5.787e-7, 'qg_filterfac': 23.6, 'qg_f': None, 'qg_g': 9.81,
                  'qg_beta': 1.5e-11, 'qg_rd': 15000.0, 'qg_delta': 0.25, 'qg_H1': 500,
                  'qg_U1': 0.025, 'qg_U2': 0.0, 'qg_precision': 'double', 'qg_spinup': 7500}


def _import_jax():
      try:
            import jax
            import pyqg_jax
      except ImportError as err:
            raise ImportError('The QG model (model_flag 3) needs the optional packages jax and pyqg-jax. '
                              'Install them with: pip install "DAPyr[qg]"  (or: pip install jax pyqg-jax)') from err
      jax.config.update('jax_enable_x64', True)
      return jax, pyqg_jax


def state_size(model_params: dict) -> int:
      nx = int(model_params['qg_nx'])
      ny = nx if model_params.get('qg_ny') is None else int(model_params['qg_ny'])
      return 2*nx*ny


class QGModel:
      '''pyqg-jax two-layer QG model with batched forecasts on DAPyr state vectors.

      Parameters
      ----------
      model_params : dict
            Expt model_params (keys qg_*; see DEFAULT_PARAMS).
      dt : float
            Model time step in seconds.
      '''

      def __init__(self, model_params: dict, dt: float):
            jax, pyqg_jax = _import_jax()
            self._jax = jax
            kwargs = {key: model_params.get('qg_' + key, DEFAULT_PARAMS['qg_' + key]) for key in PARAM_KEYS}
            precision = str(model_params.get('qg_precision', 'double')).lower()
            if precision not in ('double', 'single'):
                  raise ValueError(f'qg_precision must be "double" or "single", got {precision}')
            kwargs['precision'] = (pyqg_jax.state.Precision.DOUBLE if precision == 'double'
                                   else pyqg_jax.state.Precision.SINGLE)
            self.params = dict(kwargs)
            self.dt = dt
            self.base_model = pyqg_jax.qg_model.QGModel(**kwargs)
            self.stepped_model = pyqg_jax.steppers.SteppedModel(self.base_model,
                                                                pyqg_jax.steppers.AB3Stepper(dt=dt))
            # Spectral-state template; its q is replaced by the state to advance
            self._template = self.base_model.create_initial_state(jax.random.key(0))
            self.shape = tuple(int(n) for n in self._template.q.shape)  # (nz, ny, nx)
            self.nz, self.ny, self.nx = self.shape
            self.Nx = int(np.prod(self.shape))
            self.dtype = self._template.q.dtype
            self.dx = float(self.base_model.L)/self.nx
            self.dy = float(self.base_model.W)/self.ny
            # Distance between the layers (mean of the two layer thicknesses), as in the source code
            self.dz = float(np.mean(np.asarray(self.base_model.Hi)))
            self.Ubg = np.array([kwargs['U1'], kwargs['U2']], dtype=float)
            self._wind_ops = {}

            stepped_model, template = self.stepped_model, self._template

            def rollout(q, num_steps):
                  # Fresh AB3 history at every forecast start (ablevel 0: Euler, AB2, then AB3)
                  stepper_state = stepped_model.initialize_stepper_state(template.update(q=q))

                  def step(carry, _):
                        return stepped_model.step_model(carry), None
                  final, _ = jax.lax.scan(step, stepper_state, None, length=num_steps)
                  return final.state.q
            self._rollout_batch = jax.jit(jax.vmap(rollout, in_axes=(0, None)), static_argnums=1)

      def forecast(self, x: np.ndarray, steps: int, chunk: int = None):
            '''Advance states by `steps` model time steps.

            Parameters
            ----------
            x : np.ndarray
                  State (Nx,) or ensemble (Nx, Ne).
            steps : int
                  Number of model time steps.
            chunk : int, optional
                  Members per jax call (default: all at once).

            Returns
            -------
            xf : np.ndarray
                  Advanced state(s), float64, same shape as x.
            model_errors : np.ndarray
                  (Ne,) integer flags, 1 where a member has non-finite values.
            '''
            x = np.asarray(x)
            single = x.ndim == 1
            X = x[:, None] if single else x
            Ne = X.shape[1]
            q = X.T.reshape((Ne,) + self.shape)
            chunk = Ne if chunk is None else int(chunk)
            out = []
            for i in range(0, Ne, chunk):
                  qi = self._jax.numpy.asarray(q[i:i+chunk], dtype=self.dtype)
                  out.append(np.asarray(self._rollout_batch(qi, int(steps)), dtype=float))
            xf = np.concatenate(out, axis=0).reshape(Ne, self.Nx).T
            model_errors = (~np.all(np.isfinite(xf), axis=0)).astype(int)
            if single:
                  return xf[:, 0], int(model_errors[0])
            return np.ascontiguousarray(xf), model_errors

      def init_condition(self, rng: np.random.Generator, Ne: int):
            '''Random initial PV fields (pyqg-jax initialization) for the truth and Ne members.

            The jax key is drawn from rng (the experiment's seeded generator); truth and
            members use independent split keys. Returns xt_0 (Nx,), xf_0 (Nx, Ne).
            '''
            jax = self._jax
            keys = jax.random.split(jax.random.key(int(rng.integers(0, 2**31 - 1))), Ne + 1)
            q0 = jax.vmap(self.base_model.create_initial_state)(keys).q
            x0 = np.asarray(q0, dtype=float).reshape(Ne + 1, self.Nx).T
            return x0[:, 0].copy(), np.ascontiguousarray(x0[:, 1:])

      def wind_operator(self, points: np.ndarray, obs_vars=('u', 'v'), include_background: bool = True):
            '''Cached WindOperator for the given observation points (see WindOperator).'''
            key = (tuple(np.asarray(points).tolist()), tuple(obs_vars), bool(include_background))
            if key not in self._wind_ops:
                  self._wind_ops[key] = WindOperator(self, points, obs_vars, include_background)
            return self._wind_ops[key]

      def wind_operator_xy(self, positions: np.ndarray, obs_vars=('u', 'v'), include_background: bool = True):
            '''Cached OffGridWindOperator for observation positions (layer, x, y) (see OffGridWindOperator).'''
            positions = np.asarray(positions, dtype=float)
            key = ('xy', positions.tobytes(), positions.shape, tuple(obs_vars), bool(include_background))
            if key not in self._wind_ops:
                  self._wind_ops[key] = OffGridWindOperator(self, positions, obs_vars, include_background)
            return self._wind_ops[key]


class WindOperator:
      '''Wind observations h(x): u and/or v at grid points, from the PV state.

      Parameters
      ----------
      qg : QGModel
      points : np.ndarray
            Flat state indices (layer, y, x order) of the observation points.
      obs_vars : sequence of 'u', 'v'
            Observed components; observations are ordered variable-major
            (all points of obs_vars[0], then all points of obs_vars[1], ...).
      include_background : bool
            Add the background zonal flow U of each layer to u.

      Calling the operator on (Nx,) or (Nx, Ne) returns (Ny,) or (Ny, Ne), float64.
      '''

      def __init__(self, qg: QGModel, points, obs_vars=('u', 'v'), include_background: bool = True):
            jax = qg._jax
            jnp = jax.numpy
            obs_vars = tuple(obs_vars)
            for var in obs_vars:
                  if var not in ('u', 'v'):
                        raise ValueError(f'obs_vars entries must be "u" or "v", got {var}')
            self.points = np.asarray(points, dtype=int)
            self.obs_vars = obs_vars
            self.Ny = len(obs_vars)*len(self.points)
            self._jax = jax
            self.dtype = qg.dtype
            base_model, template, shape = qg.base_model, qg._template, qg.shape
            Ubg = jnp.asarray(qg.Ubg if include_background else np.zeros(2))[:, None, None]
            idx = jnp.asarray(self.points)

            def q_to_obs(q_flat):
                  full = base_model.get_full_state(template.update(q=q_flat.reshape(shape)))
                  fields = {'u': full.u + Ubg, 'v': full.v}
                  return jnp.concatenate([fields[var].reshape(-1)[idx] for var in obs_vars])
            self._apply = jax.jit(jax.vmap(q_to_obs, in_axes=1, out_axes=1))

      def __call__(self, x: np.ndarray, chunk: int = 256) -> np.ndarray:
            x = np.asarray(x)
            single = x.ndim == 1
            X = x[:, None] if single else x
            out = [np.asarray(self._apply(self._jax.numpy.asarray(X[:, i:i+chunk], dtype=self.dtype)), dtype=float)
                   for i in range(0, X.shape[1], chunk)]
            hx = np.concatenate(out, axis=1)
            return hx[:, 0] if single else hx


def _phase_rows(coord, n, d):
      '''Trigonometric-interpolation rows exp(i k coord) for the n FFT wavenumbers of a periodic grid with spacing d
      (grid index m at coord m*d). The Nyquist wavenumber (even n) uses cos(k coord), so that the series of a real
      field is real and equals the grid values at the grid points.'''
      k = 2*np.pi*np.fft.fftfreq(n, d=d)
      E = np.exp(1j*np.outer(coord, k))
      if n % 2 == 0:
            E[:, n//2] = np.cos(coord*np.pi/d)
      return E


class OffGridWindOperator:
      '''Wind observations h(x) at arbitrary horizontal positions: u and/or v evaluated exactly from the model's
      Fourier series (trigonometric interpolation of the spectral u, v fields), linear in q.

      Parameters
      ----------
      qg : QGModel
      positions : np.ndarray
            (Np, 3) rows (layer, x, y): layer index (0 upper, 1 lower) and horizontal position in m. Coordinates
            are those of the state arrays: grid index (j, i) sits at (x, y) = (i*dx, j*dy); x, y are periodic
            with periods L and W.
      obs_vars : sequence of 'u', 'v'
            Observed components; observations are ordered variable-major (all positions of obs_vars[0], ...).
      include_background : bool
            Add the background zonal flow U of each layer to u.

      At grid points the values equal the gridded u, v of WindOperator to round-off.
      Calling the operator on (Nx,) or (Nx, Ne) returns (Ny,) or (Ny, Ne), float64.
      '''

      def __init__(self, qg: QGModel, positions, obs_vars=('u', 'v'), include_background: bool = True):
            jax = qg._jax
            jnp = jax.numpy
            obs_vars = tuple(obs_vars)
            for var in obs_vars:
                  if var not in ('u', 'v'):
                        raise ValueError(f'obs_vars entries must be "u" or "v", got {var}')
            pos = np.atleast_2d(np.asarray(positions, dtype=float))
            if pos.shape[1] != 3:
                  raise ValueError('positions must be (Np, 3) rows (layer, x, y)')
            layer = pos[:, 0].astype(int)
            if np.any(layer < 0) or np.any(layer >= qg.nz):
                  raise ValueError(f'layer indices must be in 0..{qg.nz - 1}')
            self.positions = pos
            self.obs_vars = obs_vars
            self.Ny = len(obs_vars)*len(pos)
            self._jax = jax
            self.dtype = qg.dtype
            nz, ny, nx = qg.shape
            Ex = _phase_rows(pos[:, 1], nx, qg.dx)/nx      # (Np, nx)
            Ey = _phase_rows(pos[:, 2], ny, qg.dy)/ny      # (Np, ny)
            Ex, Ey, lay = jnp.asarray(Ex), jnp.asarray(Ey), jnp.asarray(layer)
            base_model, template, shape = qg.base_model, qg._template, qg.shape
            Ubg = jnp.asarray(qg.Ubg if include_background else np.zeros(2))[:, None, None]

            def evaluate(field):
                  F = jnp.fft.fft2(field)[lay]                # (Np, ny, nx)
                  return jnp.real(jnp.einsum('pa,pab,pb->p', Ey, F, Ex))

            def q_to_obs(q_flat):
                  full = base_model.get_full_state(template.update(q=q_flat.reshape(shape)))
                  fields = {'u': full.u + Ubg, 'v': full.v}
                  return jnp.concatenate([evaluate(fields[var]) for var in obs_vars])
            self._apply = jax.jit(jax.vmap(q_to_obs, in_axes=1, out_axes=1))

      def __call__(self, x: np.ndarray, chunk: int = 256) -> np.ndarray:
            x = np.asarray(x)
            single = x.ndim == 1
            X = x[:, None] if single else x
            out = [np.asarray(self._apply(self._jax.numpy.asarray(X[:, i:i+chunk], dtype=self.dtype)), dtype=float)
                   for i in range(0, X.shape[1], chunk)]
            hx = np.concatenate(out, axis=1)
            return hx[:, 0] if single else hx


def station_positions(obs_xy, obs_layers=(0, 1)) -> np.ndarray:
      '''(len(obs_layers)*S, 3) rows (layer, x, y) of S stations (x, y) observed in each layer (layer-major).'''
      xy = np.atleast_2d(np.asarray(obs_xy, dtype=float))
      return np.concatenate([np.column_stack([np.full(len(xy), float(k)), xy]) for k in obs_layers])


def _gc_or_gauss(r2, loc_fn):
      if loc_fn == 'gc':
            from .MISC import gaspari_cohn
            return gaspari_cohn(np.sqrt(r2), 1.0)
      if loc_fn != 'gauss':
            raise ValueError(f"loc_fn must be 'gauss' or 'gc', got {loc_fn}")
      return np.exp(-0.5*r2)


def localization_rows_xy(positions, shape, roi_x: float, roi_y: float, roi_z: float,
                         dx: float, dy: float, dz: float, loc_fn: str = 'gauss') -> np.ndarray:
      '''As localization_rows, for observation positions (layer, x, y) (OffGridWindOperator coordinates): periodic
      horizontal distances from (x, y) to the grid points (i*dx, j*dy), vertical distance dz*|layer difference|.
      For positions on grid points the rows equal localization_rows. Returns (Np, Nx).'''
      nz, ny, nx = shape
      pos = np.atleast_2d(np.asarray(positions, dtype=float))
      Lx, Ly = nx*dx, ny*dy
      ddx = np.abs(np.arange(nx)[None, :]*dx - pos[:, 1:2]) % Lx
      ddx = np.minimum(ddx, Lx - ddx)
      ddy = np.abs(np.arange(ny)[None, :]*dy - pos[:, 2:3]) % Ly
      ddy = np.minimum(ddy, Ly - ddy)
      ddz = dz*np.abs(np.arange(nz)[None, :] - pos[:, 0:1])
      r2 = ((ddz/roi_z)**2)[:, :, None, None] + ((ddy/roi_y)**2)[:, None, :, None] + ((ddx/roi_x)**2)[:, None, None, :]
      return _gc_or_gauss(r2, loc_fn).reshape(len(pos), nz*ny*nx)


def localization_obs_xy(positions, shape, roi_x: float, roi_y: float, roi_z: float,
                        dx: float, dy: float, dz: float, loc_fn: str = 'gauss') -> np.ndarray:
      '''Localization between observation positions (layer, x, y), same distances as localization_rows_xy.
      Returns (Np, Np).'''
      nz, ny, nx = shape
      pos = np.atleast_2d(np.asarray(positions, dtype=float))
      Lx, Ly = nx*dx, ny*dy
      ddx = np.abs(pos[:, None, 1] - pos[None, :, 1]) % Lx
      ddx = np.minimum(ddx, Lx - ddx)
      ddy = np.abs(pos[:, None, 2] - pos[None, :, 2]) % Ly
      ddy = np.minimum(ddy, Ly - ddy)
      ddz = dz*np.abs(pos[:, None, 0] - pos[None, :, 0])
      return _gc_or_gauss((ddx/roi_x)**2 + (ddy/roi_y)**2 + (ddz/roi_z)**2, loc_fn)


def obs_points(shape, obs_layers=(0, 1), obf_x: int = 1, obf_y: int = 1) -> np.ndarray:
      '''Flat state indices of grid points with x % obf_x == 0 and y % obf_y == 0 in the given layers.'''
      nz, ny, nx = shape
      mask_h = (np.arange(nx)[None, :] % obf_x == 0) & (np.arange(ny)[:, None] % obf_y == 0)
      mask = np.zeros(shape, dtype=bool)
      for k in obs_layers:
            if not 0 <= int(k) < nz:
                  raise ValueError(f'obs_layers entry {k} outside 0..{nz - 1}')
            mask[int(k)] = mask_h
      return np.flatnonzero(mask.ravel())


def localization_rows(points, shape, roi_x: float, roi_y: float, roi_z: float,
                      dx: float, dy: float, dz: float, loc_fn: str = 'gauss') -> np.ndarray:
      '''Localization weights between grid points and every state variable.

      Distances: periodic horizontal Dx, Dy and vertical Dz = dz*|layer difference|
      (same units as dx, dy, dz), scaled by roi_x, roi_y, roi_z:
            r = sqrt((Dx/roi_x)**2 + (Dy/roi_y)**2 + (Dz/roi_z)**2).
      loc_fn 'gauss' (default): rho = exp(-r**2/2), i.e. roi_* are Gaussian standard
      deviations. Row i equals row points[i] of the Nx x Nx matrix kron(B_z, B_h) of the
      source code (periodic anisotropic 3-D Gaussian), computed in float64 without forming
      that matrix.
      loc_fn 'gc': rho = MISC.gaspari_cohn(r, 1), i.e. roi_* are Gaspari-Cohn half-widths
      (rho = 0 beyond r = 2, i.e. beyond 2*roi_x along x). The Gaussian with the same
      curvature at 0 has standard deviation roi*sqrt(3/10).

      Returns
      -------
      np.ndarray
            (len(points), Nx)
      '''
      nz, ny, nx = shape
      points = np.asarray(points, dtype=int)
      k, j, i = np.unravel_index(points, shape)
      ddx = np.abs(np.arange(nx)[None, :] - i[:, None])
      ddx = dx*np.minimum(ddx, nx - ddx)
      ddy = np.abs(np.arange(ny)[None, :] - j[:, None])
      ddy = dy*np.minimum(ddy, ny - ddy)
      ddz = dz*np.abs(np.arange(nz)[None, :] - k[:, None])
      if loc_fn == 'gc':
            from .MISC import gaspari_cohn
            r2 = ((ddz/roi_z)**2)[:, :, None, None] + ((ddy/roi_y)**2)[:, None, :, None] + ((ddx/roi_x)**2)[:, None, None, :]
            return gaspari_cohn(np.sqrt(r2), 1.0).reshape(len(points), nz*ny*nx)
      if loc_fn != 'gauss':
            raise ValueError(f"loc_fn must be 'gauss' or 'gc', got {loc_fn}")
      wx = np.exp(-0.5*(ddx/roi_x)**2)  # (Np, nx)
      wy = np.exp(-0.5*(ddy/roi_y)**2)  # (Np, ny)
      wz = np.exp(-0.5*(ddz/roi_z)**2)  # (Np, nz)
      rho = wz[:, :, None, None]*wy[:, None, :, None]*wx[:, None, None, :]
      return rho.reshape(len(points), nz*ny*nx)
