'''Initialize, configure, and run data assimilation experiments with toy models.'''

__all__ = ['MISC', 'MODELS', 'DA', 'OBS_ERRORS']


import numpy as np
import multiprocessing as mp
import copy
import ast
from functools import partial
from . import MODELS
from . import MISC
from . import DA
from . import OBS_ERRORS
from . import INFLATION
from . import QG
import xarray as xr
from . import Exceptions as dapExceptions
import pickle
import matplotlib.pyplot as plt
import warnings

from importlib import reload
reload(OBS_ERRORS)
reload(DA)

class Expt:
      '''Initialize a Data Assimilation experiment and configurable parameters.

      Attributes
      -----------
      modelParams: dict
            A dictionary containing all parameters initializing the chosen toy model.
      obsParams: dict
            A dictionary containing all parameters initializing observations.
      basicParams: dict
            A dictionary containing all parameters initializing basic experimental set-up.
      miscParams: dict
            A dictionary containing all parameters initializing output and other miscellaneous parameters.
      states: dict
            A dictionary containing all state vectors (model truth, observations, and initial ensemble states).

      '''

      def __init__(self, name : str, params : dict = None):
            #Expt Name
            self.exptname = name 

            #Dictionaries to store various experimental parameters
            self.modelParams= {}
            self.obsParams = {}
            self.basicParams = {}
            self.miscParams = {}
            self.states = {} #Dictionary to store all the model states

            if params is not None:
                  model_flag = params.get('model_flag')  
            else:
                  model_flag = None 
            #Initial the default parameters of an experiment
            self._initBasic(model_flag)
            self._initModel()
            self._initObs()
            self._initMisc()

            #If additional changes to the parameters are specified, change them
            if params is not None:
                  self.modExpt(params, reqUpdate=True)
            else:
            #If not, update and initalize basic ensemble member states
                  self._updateParams()

      def getParamNames(self) -> list:
            '''Retrieve all modifiable parameters in the Expt class.
            
            Parameters
            -----------
            None

            Returns
            -------
            list
                  a list of available parameters to modify
            '''
            paramList = []
            for d in [self. basicParams, self.obsParams, self.modelParams, self.miscParams]:
                  paramList.extend(list(d.keys()))
            paramList.remove('rhs')
            paramList.remove('funcptr')
            return paramList

      def __eq__(self, other):
            if not isinstance(other, Expt):
                  return False
            keys = self.getParamNames()
            equality = True
            for key in keys:
                  val1 = self.getParam(key)
                  val2 = other.getParam(key)
                  if isinstance(val1, np.ndarray):
                        equality = np.array_equal(val1, val2)
                  else:
                        equality = val1 == val2
                  if not equality:
                        return equality
            return equality


      def _spinup(self, Nx, Ne, dt, T, tau, funcptr, numPool, h_flag, H):
            #Initial Ensemble
            #Spin Up
            seed = self.getParam('seed')
            if seed >= 0:
                  rng = np.random.default_rng(seed)
            else:
                  rng = np.random.default_rng()
            if self.getParam('model_flag') == 3:
                  return self._spinup_qg(Ne, T, tau, rng)
            xt_0 = 3*np.sin(np.arange(Nx)/(6*2*np.pi))
            xt_0, model_error = MODELS.model(xt_0, dt, 100, funcptr)

            if model_error != 0:
                  warnings.warn('Model integration failed.')
                  self.modExpt({'status': 'init model error'})

            #Multiprocessing
            xf_0 = xt_0[:, np.newaxis] + 1*rng.standard_normal((Nx, Ne))
            pfunc = partial(MODELS.model, dt = dt, T = 100, funcptr=funcptr)
            
            with mp.get_context('fork').Pool(numPool) as pool:
                  pool_results  = pool.map(pfunc, [xf_0[:, i] for i in range(Ne)])
                  xf_0 = np.stack([x for x, _ in pool_results], axis = -1)
                  model_errors = np.array([y for _, y in pool_results])
            if np.any(model_errors != 0):
                  warnings.warn('Model integration failed.')
                  self.modExpt({'status': 'init model error'})
            #for n in range(Ne):
            #      xf_0[:, n], model_error = MODELS.model(xf_0[:, n], dt, 100, funcptr)
            #      if model_error != 0 :
            #           warnings.warn('Model integration failed.')
            #           self.modExpt({'status': 'init model error'})
      
            #Create Model Truth
            xt = np.zeros((Nx, T))
            xt[:,0], model_error = MODELS.model(xt_0, dt, 100, funcptr)

            if model_error != 0:
                  warnings.warn('Model integration failed.')
                  self.modExpt({'status': 'init model error'})

            for t in range(T-1):
                  xt[:, t+1], model_error = MODELS.model(xt[:, t], dt, tau, funcptr)
                  if model_error != 0:
                        warnings.warn('Model integration failed.')
                        self.modExpt({'status': 'init model error'})

            #Synthetic Observations
            true_obs_err_dist = self.getParam('true_obs_err_dist')
            true_obs_err_params = self.getParam('true_obs_err_params')

            match h_flag:
                  case 0:
                        Y_perf = np.matmul(H,xt)[:, :, np.newaxis]
                  case 1:
                        Y_perf = np.matmul(H, xt**2 )[:, :, np.newaxis] 
                  case 2:
                        Y_perf = np.matmul(H, np.log(np.abs(xt)))[:, :, np.newaxis] 
                  case _:
                        raise ValueError(f'Invalid Option Selected for Measurement Operator h: {h_flag}')

            Y = Y_perf + OBS_ERRORS.sample_errors(Y_perf, true_obs_err_dist, true_obs_err_params, rng)

            return xf_0, xt, Y

      def _spinup_qg(self, Ne, T, tau, rng):
            '''QG (model_flag 3): truth and members from independent random initial PV fields
            (jax keys drawn from rng, i.e. from the experiment seed), each spun up by qg_spinup
            model steps; truth cycled every tau steps; synthetic observations.'''
            qg = self.modelParams['rhs']
            spinup = int(self.getParam('qg_spinup'))
            xt_0, xf_0 = qg.init_condition(rng, Ne)
            xt_0, model_error = qg.forecast(xt_0, spinup)
            if model_error != 0:
                  warnings.warn('Model integration failed.')
                  self.modExpt({'status': 'init model error'})
            xf_0, model_errors = qg.forecast(xf_0, spinup)
            if np.any(model_errors != 0):
                  warnings.warn('Model integration failed.')
                  self.modExpt({'status': 'init model error'})
            xt = np.zeros((qg.Nx, T))
            xt[:, 0] = xt_0
            for t in range(T-1):
                  xt[:, t+1], model_error = qg.forecast(xt[:, t], tau)
                  if model_error != 0:
                        warnings.warn('Model integration failed.')
                        self.modExpt({'status': 'init model error'})
            Y_perf = _make_obs_operator(self)(xt)[:, :, np.newaxis]
            Y = Y_perf + OBS_ERRORS.sample_errors(Y_perf, self.getParam('true_obs_err_dist'),
                                                  self.getParam('true_obs_err_params'), rng)
            return xf_0, xt, Y

      def _configModel(self):
            model_flag = self.getParam('model_flag')
            match model_flag:
                  case 0: #Lorenz 63
                        self.modelParams['rhs'] = MODELS.make_rhs_l63(self.modelParams['model_params'])
                        self.modelParams['Nx']  = 3
                  case 1: #Lorenz 96
                        self.modelParams['rhs'] = MODELS.make_rhs_l96(self.modelParams['model_params'])
                        self.modelParams['Nx'] = 40
                  case 2: #Lorenz 05
                        self.modelParams['rhs'] = MODELS.make_rhs_l05(self.modelParams['model_params'])
                        self.modelParams['Nx'] = 480
                  case 3: #Two-layer QG (pyqg-jax); 'rhs' holds the QG model object, rebuilt like the cfuncs
                        self.modelParams['rhs'] = QG.QGModel(self.modelParams['model_params'], self.basicParams['dt'])
                        self.modelParams['Nx'] = self.modelParams['rhs'].Nx
                        self.modelParams['funcptr'] = None
                        return
            self.modelParams['funcptr'] = self.modelParams['rhs'].address
      
      def _configObs(self):
            #Extra Observation stuff
            Nx = self.modelParams['Nx']
            qg_flag = self.modelParams['model_flag'] == 3
            if qg_flag:
                  # QG: obs at every obf_x/obf_y-th grid point of the layers in obs_layers (obf, obb unused).
                  # h_flag 0-2: H is the measurement operator on q; h_flag 3 (winds): H only locates each
                  # u/v ob at its grid point (localization), h(x) is the wind operator.
                  qg = self.modelParams['rhs']
                  obs_pos = None
                  if self.obsParams['h_flag'] == 3 and self.obsParams.get('obs_xy') is not None:
                        # Off-grid stations: obs rows (var, layer, station); H marks the nearest grid point (not
                        # used for localization, which is measured from the station positions)
                        obs_pos = np.tile(QG.station_positions(self.obsParams['obs_xy'], self.obsParams['obs_layers']),
                                          (len(self.obsParams['obs_vars']), 1))
                        ii = np.rint(obs_pos[:, 1]/qg.dx).astype(int) % qg.nx
                        jj = np.rint(obs_pos[:, 2]/qg.dy).astype(int) % qg.ny
                        points = np.ravel_multi_index((obs_pos[:, 0].astype(int), jj, ii), qg.shape)
                  else:
                        points = QG.obs_points(qg.shape, self.obsParams['obs_layers'], self.obsParams['obf_x'], self.obsParams['obf_y'])
                        if self.obsParams['h_flag'] == 3:
                              points = np.tile(points, len(self.obsParams['obs_vars']))
                  H = np.zeros((len(points), Nx))
                  H[np.arange(len(points)), points] = 1.0
            else:
                  if self.obsParams['h_flag'] == 3:
                        raise ValueError('h_flag 3 (QG winds) requires model_flag 3 (QG)')
                  H = np.eye(Nx) #Linear Measurement Operator
                  H = H[self.obsParams['obb']:Nx-self.obsParams['obb']:self.obsParams['obf'], :]
            self.obsParams['H'] = H
            Ny = len(H)
            self.obsParams['Ny'] = Ny
            init_infs = self.obsParams['init_infs']
            if self.obsParams['inf_flag'] == 3: #Anderson Inflation
                  self.obsParams['infs'] = np.ones((Nx,))*init_infs
                  self.obsParams['infs_y'] = np.ones((Ny,))*init_infs
                  self.obsParams['var_infs'] = np.ones((Nx,))*init_infs
                  self.obsParams['var_infs_y'] = np.ones((Ny,))*init_infs
            #Create localization matrices ('gauss' for experiments saved before loc_fn existed)
            loc_fn = self.obsParams.get('loc_fn', 'gauss')
            if qg_flag:
                  # Localization rows of the obs points only (H C without the Nx x Nx matrix)
                  self.obsParams['C_obs'] = None
                  if obs_pos is not None:
                        roi = (self.obsParams['roi_x'], self.obsParams['roi_y'], self.obsParams['roi_z'], qg.dx, qg.dy, qg.dz)
                        if self.obsParams['localize'] == 1:
                              self.obsParams['C'] = QG.localization_rows_xy(obs_pos, qg.shape, *roi, loc_fn)
                              self.obsParams['C_obs'] = QG.localization_obs_xy(obs_pos, qg.shape, *roi, loc_fn)
                        else:
                              self.obsParams['C'] = np.ones((Ny, Nx))
                              self.obsParams['C_obs'] = np.ones((Ny, Ny))
                        return
                  if self.obsParams['localize'] == 1:
                        self.obsParams['C'] = QG.localization_rows(points, qg.shape, self.obsParams['roi_x'],
                                                                   self.obsParams['roi_y'], self.obsParams['roi_z'],
                                                                   qg.dx, qg.dy, qg.dz, loc_fn)
                  else:
                        self.obsParams['C'] = np.ones((Ny, Nx))
                  return
            if self.obsParams['localize']==1:
                  C = MISC.create_periodic(self.obsParams['roi'], Nx, 1/Nx, loc_fn)
                  #C_kf = MISC.create_periodic(self.obsParams['roi_kf'], Nx, 1/Nx)
                  #C_pf = MISC.create_periodic(self.obsParams['roi_pf'], Nx, 1/Nx)
            else:
                  C = np.ones((Nx, Nx))
                  #C_kf = np.ones((Nx, Nx))
                  #C_pf = np.ones((Nx, Nx))
            self.obsParams['C'] = np.matmul(H, C)
            #self.obsParams['C_kf'] = np.matmul(H, C_kf)
            #self.obsParams['C_pf'] = np.matmul(H, C_pf)

      def _clearAttributes(self):
            needed_attrs = ['exptname', 'modelParams', 'obsParams', 'basicParams', 'miscParams', 'states']
            all_attrs = list(self.__dict__.keys())
            for attr in np.setdiff1d(all_attrs, needed_attrs):
                  self.__delattr__(attr)

      def _updateParams(self):
            #Clear old RMSE, spread, and saved runtime attributes
            self._clearAttributes()
            #Model Truth            
            dt = self.basicParams['dt']
            Ne = self.basicParams['Ne']
            T = self.basicParams['T']
            tau = self.obsParams['tau']

            #Reset Error Flag
            self.basicParams['error_flag'] = 0
            
            self._configModel()

            self._configObs()

            Nx = self.getParam('Nx')
            h_flag = self.getParam('h_flag')
            H = self.getParam("H")
            #Do model spinup
            xf_0, xt, Y = self._spinup(Nx, Ne, dt, T, tau, self.getParam('funcptr'), self.getParam('NumPool'), h_flag, H)

            self.states['xf_0'] = xf_0
            self.states['xt'] = xt
            self.states['Y'] = Y

            #Initialize Variables for storage

            if self.getParam('saveEns') != 0:
                  self.x_ens = np.zeros((Nx, Ne, T))*np.nan #All Ensemble Members over time period
            if self.getParam('saveForecastEns') !=0:
                  self.x_fore_ens = np.zeros((Nx, Ne, T))
            if self.getParam('saveEnsMean') != 0:
                  self.x_ensmean = np.zeros((Nx, T))*np.nan

            self.rmse = np.zeros((T,)) #RMSE of Expt
            self.rmse_prior = np.zeros((T,))
            self.spread = np.zeros((T,2)) #Spread of Expt Prio/Posterior

      #Modify the Experiment Parameters
      def _initBasic(self, model_flag = None):
            self.basicParams['T'] = 100
            match model_flag:
                  case 0: #L63
                        self.basicParams['dt'] = 0.01
                  case 1: #L96
                        self.basicParams['dt'] = 0.05
                  case 2: #L05
                        self.basicParams['dt'] = 0.05
                  case 3: #QG (seconds)
                        self.basicParams['dt'] = 14400
                  case _: #None Case
                        self.basicParams['dt'] = 0.01
            self.basicParams['Ne'] = 10
            self.basicParams['expt_flag'] = 0
            self.basicParams['error_flag'] = 0
            self.basicParams['seed'] = -1
      def _initObs(self):
            self.obsParams['h_flag'] = 0 #Linear Operator
            self.obsParams['tau'] = 1     #Model steps between observations
            self.obsParams['obf'] = 1   #Observation spatial frequency: spacing between variables
            self.obsParams['obb'] = 0   #Observation buffer: number of variables to skip when generating obs
            #QG (model_flag 3) observation network
            self.obsParams['obf_x'] = 1   #Observe every obf_x-th grid point in x
            self.obsParams['obf_y'] = 1   #Observe every obf_y-th grid point in y
            self.obsParams['obs_layers'] = (0, 1)   #Observed layers (0 upper, 1 lower)
            self.obsParams['obs_vars'] = ('u', 'v') #Wind components observed with h_flag 3
            self.obsParams['include_background'] = True #h_flag 3: u includes the background flow U of each layer
            self.obsParams['obs_xy'] = None #QG h_flag 3: (S, 2) station positions (x, y) in m (grid index i at x = i*dx);
                                            #None = grid points every obf_x/obf_y. Stations are observed in each obs_layer.
            #Localization
            self.obsParams['localize'] = 1
            self.obsParams['roi'] = 0.005
            self.obsParams['roi_x'] = 50000.0 #QG: localization radii (m) in x, y and between layers (~3 grid spacings at qg_nx 64);
            self.obsParams['roi_y'] = 50000.0 #    Gaussian standard deviations, or GC half-widths with loc_fn 'gc'
            self.obsParams['roi_z'] = 1250.0  #QG: mean layer distance, so the two layers are coupled (rho ~0.6 Gaussian, 5/24 GC)
            self.obsParams['loc_fn'] = 'gauss' #'gauss' or 'gc' (Gaspari-Cohn): roi (L63/L96/L05) / roi_x, roi_y, roi_z (QG) are
                                               #then GC half-widths (support 2*roi); see MISC.create_periodic, QG.localization_rows
            #EnKF Parameters
            self.obsParams['inf_flag'] = 0 #Default No Inflation
            self.obsParams['gamma'] = 0.30
            self.obsParams['init_infs'] = 0.8
            #LPF Parameters
            self.obsParams['kddm_flag'] = 0
            self.obsParams['min_res'] = 0.0
            self.obsParams['maxiter'] = 1
            self.obsParams['Nt_eff'] = 0.4
            self.obsParams['n_moments'] = 4       #Moments fitted by the Cornish-Fisher merge (2, 3 or 4)
            self.obsParams['merge_flag'] = 0      #0: Cornish-Fisher moment matching, 1: rank quantile mapping
            self.obsParams['qm_moments'] = 2      #Quantile-mapping adjustment: 2 mean+variance, 1 mean, 0 none
            self.obsParams['resample_neff'] = 1.0 #Resample/merge an ob only if its Neff < resample_neff*Ne
            self.obsParams['min_weight'] = 1e-15  #Likelihood weight floor (min normalized weight * Ne); 0 = off
            self.obsParams['abs_floors'] = False  #True: old absolute merge floors (1e-12, 1e-5) instead of relative ones
            self.obsParams['rehx'] = True         #LPF: recompute h(x) from the updated state before each tempering pass after the first
            self.obsParams['sparse'] = False      #LPF and EnSRF: update only rows with rho > 0 per ob (exact for the EnSRF; LPF: bootstrap PF at rho = 1)
            self.obsParams['use_numba'] = False   #LPF and EnSRF: numba kernels (LPF weights/moments/CF merge; EnSRF per-ob update, Anderson inflation); agree to rounding
            self.obsParams['fast_sparse'] = False #LPF (with sparse): fused numba sparse pass; non-exact, verify by scores
            self.obsParams['fused'] = False       #LPF and EnSRF: whole observation loop (of each pass) in numba (threads over rows); same arithmetic as use_numba (LPF: equal to rounding on x86)

            #Observation Error Distribution Parameters
            default_gaussian_params = {'mu': 0, 'sigma' : 1}
            self.obsParams['true_obs_err_dist'] = 0
            self.obsParams['true_obs_err_params'] = default_gaussian_params
            self.obsParams['assumed_obs_err_dist'] = 0
            self.obsParams['assumed_obs_err_params'] = default_gaussian_params

            #Parameters related to observation quality control
            self.obsParams['qc_flag'] = 0
      def _initModel(self):
            self.modelParams['model_flag'] = 0
            #Store the default parameters for all the possible models here
            params = {'s': 10, 'r': 28, 'b':8/3, 'F': 8, 
                      'l05_F':15, 'l05_Fe':15,
                      'l05_K':32, 'l05_I':12, 
                      'l05_b':10.0, 'l05_c':2.5}
            params.update(QG.DEFAULT_PARAMS) #Two-layer QG (model_flag 3), see QG.py
            self.modelParams['model_params'] = params
      def _initMisc(self):
            #Output Parameters
            self.miscParams['status'] = 'init'
            self.miscParams['output_dir'] = './'
            self.miscParams['saveEns'] = 0
            self.miscParams['saveEnsMean'] = 1
            self.miscParams['saveForecastEns'] = 0

            #Default Singular Vector Parameters
            self.miscParams['doSV'] = 0 #0 for false, 1 for true
            self.miscParams['stepSV'] = 1 #how many timesteps to skip for each SV calculation
            self.miscParams['forecastSV'] = 4 # Optimization time interval for SV calculation
            self.miscParams['outputSV'] = self.getParam('output_dir') #output directory for SV calculation files
            self.miscParams['storeCovar']= 0 #Store the covariances 

            self.miscParams['numPool'] = 8

      def resetParams(self):
            '''Reset all Expt parameters to their default values.'''
            self.__init__(self.exptname)

      def modExptName(self, exptname : str) -> None:
            '''Modify the name of the Experiment

            Parameters
            -----------
            exptname : str
                  New experiment name

            '''
            self.exptname = exptname

      def modExpt(self, params : dict, reqUpdate: bool = False):
            '''Modify a parameter in the Expt class, recalculating new initial states if necessary.

            Note
            ------
            Modifying most parameters will cause a recalculation of all state vectors. To maintain consistent ensemble states across modification, consider setting the `seed` parameter in your experiment.

            Parameters
            -----------
            params : dict
                  A dictionary containing the parameter to modify and its new modified value
            reqUpdate : bool
                  A boolean determining whether recalculation of new states should be forced

            '''
            #CHECK Think about whether reseting experiment status should be done in _updateParams or here
            # Because modding the miscParams outDir technically doesn't change anything, but the status will get reset

            #Reset Experiment Status since a parameter has been modified
            self.miscParams['status'] = 'init'

            #Check if updating ensemble spinup required
            updateRequired = False
            for key, val in params.items():
                  if self.basicParams.get(key) is not None:
                        self.basicParams[key] = val
                        if key != 'expt_flag':
                              updateRequired = True
                  elif self.modelParams.get(key) is not None:
                        updateRequired = True
                        if key =='model_params':
                              model_params = self.modelParams[key]
                              for pkey, pval in val.items():
                                    model_params[pkey] = pval
                              self.modelParams['model_params'] = model_params
                        else:
                              self.modelParams[key] = val
                  elif self.obsParams.get(key) is not None:
                        updateRequired = True
                        self.obsParams[key] = val
                  elif self.miscParams.get(key) is not None:
                        self.miscParams[key] = val
                  elif key == 'obs_xy': # default None (grid-point network)
                        updateRequired = True
                        self.obsParams[key] = None if val is None else np.asarray(val, dtype=float)
                  else:
                        warnings.warn('({}, {}) key-value pair not in available configurable parameters. Ignoring.'.format(key, val))
            #Only update parameters if they affect model spinup
            if updateRequired or reqUpdate:
                  self._updateParams()

      def __str__(self):
            #Basic Model Setup Print
            ret_str = f'''
            ------------------
            Basic Information
            ------------------
            Experiment Name: {self.exptname}
            Ne: {self.basicParams['Ne']} # Number of Ensemble Members
            T: {self.basicParams['T']} # Number of Time Periods
            dt: {self.basicParams['dt']} # Width of Timesteps
            seed: {self.getParam('seed')} # Sets a seed for the random number generator, set to -1 to turn off

            ------------------
            Model Information
            ------------------
            model_flag: {self.modelParams['model_flag']} # Model used in forward integration
                  0: Lorenz 1963 (Nx = 3)
                  1: Lorenz 1996 (Nx = 40)
                  2: Lorenz 2005 (Nx  = 480)
                  3: Two-layer QG, pyqg-jax (Nx = 2*qg_nx*qg_ny; needs jax, pyqg-jax)
            Nx: {self.modelParams['Nx']} # The number of state variables
            
            params: {self.modelParams['model_params']} # Parameters to tune each forecast model
            Above is a list of all the parameters stored for use in the forecast model
                  Lorenz 1963: [s, r, b]
                  Lorenz 1996: [F]
                  Lorenz 2005: [l05_F, l05_Fe, l05_K, l05_I, l05_b, l05_c]
                  QG: [qg_nx, qg_ny, qg_L, qg_W, qg_rek, qg_filterfac, qg_f, qg_g, qg_beta, qg_rd, qg_delta, qg_H1, qg_U1, qg_U2, qg_precision, qg_spinup]

            ------------------------
            Observation Information
            ------------------------
            h_flag: {self.obsParams['h_flag']} # Type of measurement operator to use
                  0: Linear (x)
                  1: Quadratic (x^2)
                  2: Lognormal (log(abs(x)))
                  3: QG winds (u, v from q; model_flag 3 only)
            tau: {self.obsParams['tau']} # Number of model time steps between data assimilation cycles
            obb: {self.obsParams['obb']} # Observation buffer: number of variables to skip when generating obs
            obf: {self.obsParams['obf']} # Observation spatial frequency: spacing between variables
            obf_x, obf_y: {self.getParam('obf_x')}, {self.getParam('obf_y')} # QG: observe every obf_x-th (obf_y-th) grid point in x (y)
            obs_layers: {self.getParam('obs_layers')} # QG: observed layers
            obs_vars: {self.getParam('obs_vars')} # QG h_flag 3: observed wind components
            include_background: {self.getParam('include_background')} # QG h_flag 3: add background flow U to u
            Ny: {self.obsParams['Ny']} # Number of observations to assimilate each cycle
            true_obs_err_dist: {self.obsParams['true_obs_err_dist']} # Form of observation error distribution used to generate synthetic observations
            true_obs_err_params: {self.obsParams['true_obs_err_params']} # Parameters for distribution specified by true_obs_err_dist
            assumed_obs_err_dist: {self.obsParams['assumed_obs_err_dist']} # Form of observation error distribution assumed when assimilating observations
            assumed_obs_err_params: {self.obsParams['assumed_obs_err_params']} # Parameters for distribution specified by assumed_obs_err_dist

            ------------------------
            DA Method Parameter Information
            ------------------------
            expt_flag: {self.basicParams['expt_flag']} # DA method for update step
                  0: Ensemble Square Root Filter (EnSRF)
                  1: Local Particle Filter (LPF)
                  2: No update (xa = xf)
                  ...
            localize: {self.getParam('localize')} # Determines whether to apply localization
                  0: Off
                  1: On
            roi: {self.getParam('roi')} # Localization Radius
            roi_x, roi_y, roi_z: {self.getParam('roi_x')}, {self.getParam('roi_y')}, {self.getParam('roi_z')} # QG: localization radii (m) in x, y and between layers
            loc_fn: {self.getParam('loc_fn')} # Localization function
                  gauss: Gaussian (roi variance-like for L63/L96/L05, roi_* standard deviations for QG)
                  gc: Gaspari-Cohn (1999), roi / roi_* = half-width (zero beyond 2*roi)
            -----Kalman Filter (EnSRF)-----
            inf_flag: {self.getParam('inf_flag')} # Inflation Method
                  0: No Inflation
                  1: Relaxation to Prior Spread (RTPS)
                  2: Relaxation to Prior Perturbation (RTPP)
                  3: Anderson Adaptive Inflation
            gamma: {self.getParam('gamma')} # RTPS/RTPP parameter
            init_infs: {self.getParam('init_infs')} # Initial Mean and Variance of Inflation Parameter Estimate for Adaptive Inflation

            -----Local Particle Filter (LPF)-----
            kddm_flag: {self.getParam('kddm_flag')} # Determine whether to apply additional kernal density estimator in LPF step
                  0: Off
                  1: On
            maxiter: {self.getParam('maxiter')} # Maximum number of tempering iterations to run
            min_res: {self.getParam('min_res')} # Minimum residual
            Nt_eff: {self.getParam('Nt_eff')} # Target effective ensemble size for tempering, as a fraction of Ne
            n_moments: {self.getParam('n_moments')} # Moments fitted by the Cornish-Fisher merge (2, 3 or 4)
            merge_flag: {self.getParam('merge_flag')} # Merge method
                  0: Moment matching (Cornish-Fisher)
                  1: Rank quantile mapping
            qm_moments: {self.getParam('qm_moments')} # Quantile-mapping adjustment: 2 mean and variance, 1 mean, 0 none
            resample_neff: {self.getParam('resample_neff')} # Resample and merge an observation only if its Neff < resample_neff*Ne
            min_weight: {self.getParam('min_weight')} # Weight floor: no normalized likelihood weight below min_weight/Ne (0 = off)
            abs_floors: {self.getParam('abs_floors')} # Merge floors: False relative to each variable's scale, True old absolute values
            rehx: {self.getParam('rehx')} # Recompute h(x) before each tempering pass after the first (True) or merge the obs-space rows (False)
            ------------------------
            Miscellaneous Information
            ------------------------
            status: {self.getParam('status')} # Notes the status of the given experiment
                  init: The experiment has been initialized and spun-up, but not run using runDA
                  init error: An error occurred while spinning up the experiment
                  init model error: An error occurred in spin up during model integration
                  run DA error: An error occured while running the experiment during the DA step
                  run model error: An error occurred in the experiment run during model integration
                  completed: runDA has been called and the experiment completed without errors
            output_dir: {self.getParam('output_dir')} # Default output dir for saving experiment-related material
            saveEns: {self.getParam('saveEns')} # Determines whether full posterior ensemble state is saved at each time step
                  0: Off
                  1: On (Default)
            saveEnsMean: {self.getParam('saveEnsMean')} # Determines whether ensemble mean is saved at each time step
                  0: Off
                  1: On (Default)
            saveForecastEns: {self.getParam('saveForecastEns')} #Determines whether full prior ensemble state is saved at each time step
                  0: Off (Default)
                  1: On
            numPool: {self.getParam('numPool')} # Number of CPU cores to use when multiprocessing
            
            -----Singular Vector Configuration-----
            doSV: {self.getParam('doSV')} # Flag to switch on signular value (SV) calculation
            stepSV: {self.getParam('stepSV')} # Number of time steps between SV calculations
            forecastSV: {self.getParam('forecastSV')} # SV optimization interval (in increments of time step)
            outputSV: {self.getParam('outputSV')} # Output Directory for SV output
            storeCovar: {self.getParam('storeCovar')} # Flag to determine whether to store the Analysis and Forecast States to estimate the covariance matrices
                  0: Off (Default)
                  1: On
            '''
            return ret_str
      
      def getBasicParams(self) -> tuple:
            '''Retrieve the basic parameters describing the experiment (Ne, Nx, T, and dt).
            
            Returns
            -------
            Ne : int
                  Number of ensemble members
            Nx : int
                  Number of model states
            T : int
                  Number of time steps the experiment will run for
            dt : float
                  The model time increment
            '''
            return self.basicParams['Ne'], self.modelParams['Nx'], self.basicParams['T'], self.basicParams['dt']
      
      def getStates(self) -> tuple:
            '''
            
            Returns
            -----------
            xf_0 : numpy.ndarray
                  Initial ensemble state that begins the experiment. Size (Nx, Ne)
            xt : numpy.ndarray
                  Model truth states throughout the experiment. Size (T, Nx)
            Y : numpy.ndarray
                  Observations throughout the experiment. Size (Ny, T, 1)
            '''
            return self.getParam('xf_0'), self.getParam('xt'), self.getParam('Y')
            #return self.states['xf_0'], self.states['xt'], self.states['Y']
      
      def getParam(self, param : str):
            '''Retrieve the value of a parameter stored in the Expt class.

            Note
            ------
            `getParam` returns **immutable** instances of the state vectors `xt`, `Y`, and `xf_0`, meaning that modifying instances returned by `getParam` will not modifying the instances stored in the `Expt` object itself. To modify the states of an experiment after spinup, access them directly through the `expt.states` dictionary.

            Parameters
            -----------
            param : str
                  Name of parameter to retrieve

            Returns
            -------
            param_value
                  Value of the requested parameter
            
            '''
            if self.basicParams.get(param) is not None:
                  val =  self.basicParams.get(param)
            elif self.modelParams.get(param) is not None:
                  val =  self.modelParams.get(param)
            elif self.obsParams.get(param) is not None:
                  val =  self.obsParams.get(param)
            elif self.modelParams['model_params'].get(param) is not None:
                  val =  self.modelParams['model_params'].get(param)
            elif self.states.get(param) is not None:
                  val = self.states.get(param)
            elif self.miscParams.get(param) is not None:
                  val =  self.miscParams.get(param)
            else:
                  return None
            #return copy.deepcopy(val)
            if isinstance(val, np.ndarray) or isinstance(val, dict):
                  return copy.deepcopy(val) #Make a deepcopy so that experiment values cannot be changed
            else:
                  return val
      
      def __deepcopy__(self, memo):
            expt = type(self)("", None)
            memo[id(self)] = expt
            #Change 'rhs' and 'funcptr' because 
            #they are incompatible with the deepycopy method
            self.modelParams['rhs'] = ''
            self.modelParams['funcptr'] = ''
            for name, attr in self.__dict__.items():
                  expt.__setattr__(name, copy.deepcopy(attr, memo))
            self._configModel()
            expt._configModel()
            return expt

      def __copy__(self):
            expt = type(self)("", None)
            expt.__dict__.update(self.__dict__)
            return expt
      

      def copyStates(self, expt):
            """Copy the states (model truth, initial ensemble, and observations) from another experiment

            Parameters
            ----------
            expt : Expt 
                The experiment to copy the states from.

            Raises
            ------
            TypeError
                Experiment instance not provided.
            dapExceptions.MismatchModelSize
                Model flags do not match between experiments.
            dapExceptions.MismatchTimeSteps
                Attempting to copy from experiment with less time steps than current experiment.
            dapExceptions.MismatchObs
                Number of assimilated observations do not match between experiments.
            dapExceptions.MismatchEnsSize
                Attempting to copy from experiment with less ensemble members than current experiment.
            dapExceptions.MismatchOperator
                Measurement operator flags do not match between experiments.
            """

            if not isinstance(expt, Expt):
                  raise TypeError("expt not an instance of the Expt class")
            
            Nx1, Nx2 = self.getParam('Nx'), expt.getParam('Nx')
            T1, T2 = self.getParam('T'), expt.getParam('T')
            obf1, obf2 = self.getParam('obf'), expt.getParam('obf')
            obb1, obb2 = self.getParam('obb'), expt.getParam('obb')
            Ne1, Ne2 = self.getParam('Ne'), expt.getParam('Ne')
            h_flag1, h_flag2 = self.getParam('h_flag'), expt.getParam('h_flag')
            if Nx1 != Nx2:
                  raise dapExceptions.MismatchModelSize(Nx1, Nx2)
            elif T1 > T2:
                  raise dapExceptions.MismatchTimeSteps(T1, T2)
            elif (obf1 != obf2) or (obb1 != obb2):
                  raise dapExceptions.MismatchObs(obf1, obf2)
            elif self.getParam('model_flag') == 3 and any(
                  self.getParam(k) != expt.getParam(k) for k in ('obf_x', 'obf_y', 'obs_layers', 'obs_vars', 'include_background')):
                  raise dapExceptions.MismatchObs(self.getParam('Ny'), expt.getParam('Ny'))
            elif Ne1 > Ne2:
                  raise dapExceptions.MismatchEnsSize(Ne1, Ne2)
            elif h_flag1 != h_flag2:
                  raise dapExceptions.MismatchOperator(h_flag1, h_flag2)
            else:
                  if Ne1 < Ne2:
                        warnings.warn('Ensemble Sizes do not match between experiments. Taking subset of {}'.format(expt.exptname))
                  if T1 < T2:
                        warnings.warn('Time steps do not match between experiments. Taking subset of {}'.format(expt.exptname))
                  xf_0, xt, Y = expt.getStates()
                  self.states['xf_0'] = copy.deepcopy(xf_0[:, :Ne1])
                  self.states['xt'] = copy.deepcopy(xt)[:, :T1]
                  self.states['Y'] = copy.deepcopy(Y)[:, :T1, :]
                  
      def saveExpt(self, outputdir : str = None):
            """Save the experiment to the filesystem. Experiments are saved with the filename [exptname].expt

            Parameters
            ----------
            outputdir : str, optional
                Path to directory where to save the experiment , by default the value stored in the `output_dir` parameter.
            """
            #TODO Make sure that exptname is a valid filename, if not, convert it to one or throw an error
            if outputdir is None:
                  outputdir = self.getParam('output_dir')
            saveExpt(outputdir, self)

def loadParamFile(filename : str):
      """Create an experiment from params textfile.

      Parameters
      ----------
      filename : str
          Path to a textfile containing all configurable parameters, see sample files.

      Returns
      -------
      Expt
          An instance of the Expt class.
      """
      f = open(filename)
      lines = f.readlines()
      filtered = [x[:x.find('#')] for x in lines]
      expt_params = {}
      params = {}
      model_param_list = ['s', 'b', 'r', 'F', 
                          'l05_F', 'l05_Fe', 'l05_K', 'l05_I',
                          'l05_b', 'l05_c'] + list(QG.DEFAULT_PARAMS)
      for s in filtered:
            if s == '':
                  continue
            split = s.replace(' ', '').split('=')
            if split[0] == 'expt_name':
                  
                  expt_name = split[1].replace('\'', '').replace('\"', '')
            elif split[0] in model_param_list:
                  params[split[0]] = ast.literal_eval(split[1])
            else:
                  val = ast.literal_eval(split[1])
                  if val is str:
                        val = val.replace('\'', '').replace('\"', '')
                  expt_params[split[0]] = val
            expt_params['model_params'] = params
      f.close()
      e = Expt(expt_name, expt_params)
      return e

def saveExpt(outputdir : str, expt: Expt):
      """Save an experiment to the file system. Will save the file under 'exptname.expt'.

      Parameters
      ----------
      outputdir : str
          Path to directory where the experiment will be saved.
      expt : Expt
          The experiment instance to save.
      """
      expt.modelParams['rhs'] = ''
      expt.modelParams['funcptr'] = ''
      with open('{}/{}.expt'.format(outputdir, expt.exptname), 'wb') as f:
            pickle.dump(expt, f)
      expt._configModel()

def loadExpt(file : str):
      """Load an experiment from the filesystem.

      Parameters
      ----------
      file : str
          A string containing the filepath to the experiment.

      Returns
      -------
      Expt
          An instance of the Expt class.
      """
      with open(file, 'rb') as f:
            expt = pickle.load(f)
      expt._configModel()
      return expt

def plotLocalization(expt: Expt, ax = None):
      """Plot the localization radius of an experiment.

      Parameters
      ----------
      expt : Expt
          An Expt instance to plot localization for.
      ax : _type_, optional
          A matplotlib.pyplot `Axes` instance on which to plot localization onto, by default None. Must have a '3d' projection specified.

      Returns
      -------
      matplotlib.pyplot.Axes
          A `matplotlib.pyplot.Axes` instance.
      """
      Nx = expt.getParam('Nx')
      obb = expt.getParam('obb')
      C = expt.getParam('C')
      model_flag = expt.getParam('model_flag')
      if model_flag == 0: #L63 Case
            if ax is None:
                  fig, ax = plt.subplots(1, 1)
            xs = np.arange(Nx)
            ys = C[0, :]
            ys = np.roll(ys, -obb)
            ys = np.roll(ys, 1)
            ax.bar(xs, ys,  alpha = 0.6)
            ax.axvline(1, c = 'r',  label = r'$y_{o}$')
            ax.set_xticks(xs, labels = xs)
            ax.legend()
      elif model_flag == 1 or model_flag == 2: #L96 or L05 Case:
            if ax is None:
                  fig, ax = plt.subplots(1, 1, subplot_kw={'projection': '3d'})
            ts = np.linspace(0, 2*np.pi, Nx +1)
            xs, ys = np.cos(ts), np.sin(ts)
            zs = C[0, :]
            zs = np.roll(zs, -obb)
            zs = np.append(zs, zs[0])
            ax.plot(xs, ys, 0, c = 'k')
            ax.plot(xs, ys, 1, c = 'k')
            ax.fill_between(xs, ys, zs, xs, ys, 0, alpha = 0.6)
            ax.plot(xs[0], ys[0],[0, 1], c='r', label = r'$y_{o}$', zorder = 2)
            ax.view_init(elev=30, azim=25, roll=0)
            ax.legend()
      else: #All other potential future models
            pass
      if ax is None:
            return fig, ax

def plotExpt(expt: Expt, T: int, ax = None, plotObs = False, plotEns = True, plotEnsMean = False):
      """Plots the model truth, obs, ensembles, and ensemble mean at time T.

      Parameters
      ----------
      expt : Expt
          An Expt instance to plot
      T : int
          The time step during the experiment to plot.
      ax : matplotlib.pyplot.Axes, optional
          An instance of a matplotlib Axes to plot onto, by default None. Must have specified a '3d' projection
      plotObs : bool, optional
          A boolean to configure whether to plot observations, by default False
      plotEns : bool, optional
          A boolean to configure whether to plot ensemble members, by default True. Must have had saveEns configured to 1.
      plotEnsMean : bool, optional
          A boolean to configure whether to plot ensemble mean, by default False. Must have had saveEnsMean configured to 1.

      Returns
      -------
      matplotlib.pyplot.Axes
          A matplotlib.pyplot Axes instance

      Raises
      ------
      TypeError
          Raised if Expt instance is not passed.
      ValueError
          Raised if the Expt instance passed has not be run through `runDA()`, or an invalid time step, T, provided.

      """
      if ax is None:
            fig, ax = plt.subplots(1, 1, subplot_kw={'projection': '3d'})

      if not isinstance(expt, Expt):
            raise TypeError("expt not an instance of the Expt class")

      if expt.getParam('status') != 'completed':
            raise ValueError('Experiment has not run DA successfully')

            
      Nx = expt.getParam('Nx')
      Ne = expt.getParam('Ne')
      Nt = expt.getParam('T')
      H = expt.getParam('H')
      model_flag = expt.getParam('model_flag')

      if T < 0 or T > Nt:
            raise ValueError('Time step T ({}) not in range of Experiment ({})'.format(T, Nt))
      
      xf, xt, Y = expt.getStates()
      if plotEnsMean:
            x_ens = expt.x_ensmean[:, :T+1]
      if plotEns:
            x = expt.x_ens[:, :, :T+1]
      
      #Store all necessary information for plotting, depending on model
      if model_flag == 0:
            #Model Truth
            #Plot last 10 steps, if they exist
            diff = 10
            startT = T+1 - diff 
            if startT < 0:
                  startT = 0 
            xs_t, ys_t, zs_t = xt[0, startT:T+1], xt[1, startT:T+1], xt[2, startT:T+1]
            
            if plotEns:
                  xs, ys, zs = x[0, :, -diff:].T, x[1, :,  -diff:].T, x[2, :,  -diff:].T
            if plotEnsMean:
                  xs_ens, ys_ens, zs_ens = x_ens[0,  -diff:], x_ens[1,  -diff:], x_ens[2,  -diff:]
            if plotObs:
                  x_obs = copy.deepcopy(xt[:, T])
                  ind = np.array(np.where(H == 1))[1]
                  x_obs[ind] = Y[:, T, 0]
                  xs_y, ys_y, zs_y = x_obs[0], x_obs[1], x_obs[2]

      else:
            ts = np.linspace(0, 2*np.pi, Nx)
            xs, ys = np.cos(ts), np.sin(ts)

            #Ensemble
            if plotEns:
                  zs = x[:, :, -1]
            if plotEnsMean:
                  #Ensemble Mean
                  xs_ens, ys_ens = xs, ys 
                  zs_ens = x_ens[:, -1]

            #Obs
            if plotObs:
                  xs_y, ys_y = np.matmul(H, xs), np.matmul(H, ys)
                  zs_y = Y[:, T, 0]
            
            #Model Truth
            xs_t, ys_t = xs, ys
            zs_t = xt[:, T]
      
      #Start plotting on the axis object

      #Plot Ensemble Members
      if plotEns:
            for n in range(Ne):
                  if model_flag == 0:
                        ax.plot3D(xs[:, n], ys[:, n], zs[:, n], c = 'grey', alpha = 0.5)
                        ax.scatter(xs[-1, n], ys[-1, n], zs[-1, n], c = 'grey', alpha = 0.5)
                  else:
                        ax.plot3D(xs, ys, zs[:, n], c = 'grey', alpha = 0.5)

      #Plot Model Truth
      ax.plot3D(xs_t, ys_t, zs_t, 'blue', label = 'True')

      if model_flag==0:
            ax.scatter(xs_t[-1], ys_t[-1], zs_t[-1], c = 'blue')

      #Ensemble Mean
      if plotEnsMean:
            ax.plot3D(xs_ens, ys_ens, zs_ens, c = 'red', label = 'Post. Mean')
            if model_flag == 0:
                  ax.scatter(xs_ens[-1], ys_ens[-1], zs_ens[-1], c = 'red', label = 'Post. Mean')
      #Plot Observations
      if plotObs:
            if model_flag==0:
                  #Plot observations directly on 3d axis labels
                  #Adjust axis limits to fit points
                  old_xlim = ax.get_xlim()
                  old_ylim = ax.get_ylim()
                  old_zlim = ax.get_zlim()
                  xlim = (np.min([x_obs[0], old_xlim[0]]), np.max([x_obs[0], old_xlim[1]]))
                  ylim = (np.min([x_obs[1], old_ylim[0]]), np.max([x_obs[1], old_ylim[1]]))
                  zlim = (np.min([x_obs[2], old_zlim[0]]), np.max([x_obs[2], old_zlim[1]]))
                  for axis in ind:
                        match axis:
                              case 0: #X axis
                                    #Plot the model truth dot
                                    ax.scatter(xs_t[-1], ylim[0], zlim[0], c = 'blue')
                                    ax.scatter(x_obs[0], ylim[0], zlim[0], c = 'blue', marker = '^')
                              case 1: #Y axis
                                    ax.scatter(xlim[1], ys_t[-1], zlim[0], c = 'blue')
                                    ax.scatter(xlim[1], x_obs[1], zlim[0], c = 'blue', marker = '^')
                              case 2: #Z Axis
                                    ax.scatter(xlim[1], ylim[1], zs_t[-1], c = 'blue')
                                    ax.scatter(xlim[1], ylim[1], x_obs[2], c = 'blue', marker = '^')       
                  ax.set_xlim(xlim)
                  ax.set_ylim(ylim)
                  ax.set_zlim(zlim)

            else:
                  ax.scatter(xs_y, ys_y, zs_y, c = 'blue', marker = '^')

      #Return statement
      if ax is None:
            return fig, ax
      else:
            return ax
      

#TODO Add plotting funcitonality for Rank Histogram

def copyExpt(expt: Expt):
      """Create a deepcopy of an existing experiment

      Parameters
      ----------
      expt : Expt
          An instance of the Expt class.

      Returns
      -------
      Expt
          A copy of the experiment.
      """
      return copy.deepcopy(expt)


def _make_obs_operator(expt: Expt):
      '''h(x) of the experiment's observation network as a callable on (Nx,) or (Nx, Ne) states.'''
      H = expt.getParam('H')
      h_flag = expt.getParam('h_flag')
      match h_flag:
            case 0:
                  return lambda xx: np.matmul(H, xx)
            case 1:
                  return lambda xx: np.matmul(H, np.square(xx))
            case 2:
                  return lambda xx: np.matmul(H, np.log(np.abs(xx)))
            case 3:
                  if expt.getParam('model_flag') != 3:
                        raise ValueError('h_flag 3 (QG winds) requires model_flag 3 (QG)')
                  obs_xy = expt.obsParams.get('obs_xy')
                  if obs_xy is not None: # off-grid stations, exact spectral evaluation
                        return expt.modelParams['rhs'].wind_operator_xy(QG.station_positions(obs_xy, expt.getParam('obs_layers')),
                                                                        expt.getParam('obs_vars'),
                                                                        expt.getParam('include_background'))
                  points = np.flatnonzero(H.any(axis=0)) # unique obs points, sorted like QG.obs_points
                  return expt.modelParams['rhs'].wind_operator(points, expt.getParam('obs_vars'),
                                                               expt.getParam('include_background'))
            case _:
                  raise ValueError(f'Invalid Option Selected for Measurement Operator h: {h_flag}')

def runDA(expt: Expt, maxT : int = None):
      '''Run an experiment using its stored configurations
      
      Parameters
      ----------
      expt: Expt
            An instance of the Expt class you would like to run

      maxT : int, optional
            The maximum number of time steps to run the experiment out to.
            Must be less that the maximum time step "T" stored in the experiment. 
            If None, the experiment will run to the timestep specified by the "T" parameter.
      
      Returns
      ---------
      status : str
            A string specifying the status of the run.
      '''
      # Basic Parameters
      if expt.getParam('status') != 'init' and expt.getParam('status') != 'completed':
            raise ValueError('Experiment did not initialize successfully. Cannot run experiment further.')
      
      Ne, Nx, T, dt = expt.getBasicParams()

      if maxT is not None:
            if maxT > T:
                  raise ValueError('maxT greater than T in experiment ({} > {})'.format(maxT, T))
            T = maxT

      numPool = expt.getParam('numPool')
      #Observation Parameters
      H = expt.getParam('H')
      Ny = expt.getParam('Ny')
      tau = expt.getParam('tau')
      C = expt.getParam('C')
      Nt_eff = expt.getParam('Nt_eff')
      min_res = expt.getParam('min_res')
      kddm_flag = expt.getParam('kddm_flag')
      maxiter = expt.getParam('maxiter')
      # LPF options; experiments saved before these existed use the lpf_update defaults
      lpf_opts = {key: expt.getParam(key) for key in
                  ('n_moments', 'merge_flag', 'qm_moments', 'resample_neff', 'min_weight', 'abs_floors',
                   'sparse', 'use_numba', 'fast_sparse', 'fused')}
      lpf_opts = {key: val for key, val in lpf_opts.items() if val is not None}
      # The same Expt parameters select the EnSRF kernels (use_numba, fused, sparse)
      ensrf_opts = {key: lpf_opts[key] for key in ('use_numba', 'fused', 'sparse') if key in lpf_opts}
      # Recompute h(x) between tempering passes (default; experiments saved before the option existed get it too)
      lpf_rehx = expt.getParam('rehx') is not False and expt.getParam('rehx') != 0
      seed = expt.getParam('seed')
      # Separate stream for LPF resampling, reproducible when a seed is set
      lpf_rng = np.random.default_rng([seed, 1]) if seed is not None and seed >= 0 else np.random.default_rng()
      # Obs-obs localization: from the station positions for off-grid QG obs, else C H^T
      C_obs = expt.obsParams.get('C_obs')
      HC = np.asarray(C_obs) if C_obs is not None else np.matmul(C,H.T)
      gamma = expt.getParam('gamma')
      assumed_obs_err_dist = expt.getParam('assumed_obs_err_dist')
      assumed_obs_err_params = expt.getParam('assumed_obs_err_params')
      inf_flag = expt.getParam('inf_flag')
      infs = expt.getParam('infs')
      infs_y = expt.getParam('infs_y')
      var_infs = expt.getParam('var_infs')
      var_infs_y = expt.getParam('var_infs_y')

      #Flags
      h_flag, expt_flag= expt.getParam('h_flag'), expt.getParam('expt_flag')
      qc_flag = expt.getParam('qc_flag')

      #Model Parameters
      params, funcptr = expt.getParam('model_params'), expt.getParam('funcptr')
      saveEns = expt.getParam('saveEns')
      saveEnsMean = expt.getParam('saveEnsMean')
      saveForecastEns = expt.getParam('saveForecastEns')

      e_flag = expt.getParam('error_flag')

      #Stored Statistics
      rmse = expt.rmse
      rmse_prior = expt.rmse_prior
      spread = expt.spread

      if saveEns:
            x_ens = expt.x_ens
      if saveEnsMean:
            x_ensmean = expt.x_ensmean
      if saveForecastEns:
            x_fore_ens = expt.x_fore_ens

      # check if an observation error standard deviation was prescribed
      # this is necessary either if we are using a Kalman Filter variant
      # or if we are performing basic quality control on obs.
      if expt_flag == 0:
            if 'sigma' in assumed_obs_err_params:
                  var_y = assumed_obs_err_params['sigma'] ** 2
            else:
                  raise KeyError(f'EnSRF Selected but no observation error standard deviation provided in assumed_obs_err_params: {assumed_obs_err_params}')

      if qc_flag == 1:
            if 'sigma' in assumed_obs_err_params:
                  var_y = assumed_obs_err_params['sigma'] ** 2
            else:
                  raise KeyError(f'Obs QAQC turned on but no observation error standard deviation provided in assumed_obs_err_params: {assumed_obs_err_params}')
            

      #Open pool      
      #TODO Add exception handling in case function fails, 
      # make sure all the resources are released!
      model_flag = expt.getParam('model_flag')
      if model_flag == 3:
            # QG: batched jax forecasts in this process (no fork pool: jax is multithreaded)
            pool = None
            qg = expt.getParam('rhs')
            def ens_forecast(xx, steps):
                  return qg.forecast(xx, steps)
      else:
            pool = mp.get_context('fork').Pool(numPool)
            def ens_forecast(xx, steps):
                  pool_results = pool.map(partial(MODELS.model, dt = dt, T = steps, funcptr = funcptr),
                                          [xx[:, i] for i in range(Ne)])
                  return (np.stack([x for x, _ in pool_results], axis = -1),
                          np.array([y for _, y in pool_results]))

      #Misc Parameters
      doSV = expt.getParam('doSV')
      #SV Parameters if flag is triggered
      if doSV==1:
            countSV = 0
            stepSV = expt.getParam('stepSV')
            forecastSV = expt.getParam('forecastSV')
            outputSV = expt.getParam('outputSV')
            storeCovar = expt.getParam('storeCovar')
                  #SV output variables
            xf_sv = np.zeros((Nx, Ne))
            sv_meta = {'expt_name': expt.exptname,
                  'T': T,
                  'stepSV': stepSV
                  }
            sv_coords = {'Nx': ('Nx', np.arange(Nx)),
                        'member': ('mem', np.arange(Ne)),
                        'time': ('t', np.arange(0, T, stepSV))}
            sv_t = len(sv_coords['time'][1])
            sv_data = {'initial': (['t', 'Nx', 'mem'], np.zeros((sv_t, Nx, Ne))*np.nan),
                  'evolved': (['t', 'Nx', 'mem'], np.zeros((sv_t, Nx, Ne))*np.nan),
                  'energy': (['t', 'mem'], np.zeros((sv_t, Ne))*np.nan),
                  'evalue': (['t', 'mem'], np.zeros((sv_t, Ne))*np.nan)}
            
            if storeCovar != 0:
                  sv_covar = {'Xa': (['t', 'Nx','mem'], np.zeros((sv_t, Nx, Ne))*np.nan), 
                                            'Xf': (['t', 'Nx','mem'], np.zeros((sv_t, Nx, Ne))*np.nan)}

      # Time Loop
      xf_0, xt, Y = expt.getStates()
      xf = copy.deepcopy(xf_0)

      obs_operator = _make_obs_operator(expt)

      # Retrieve likelihood function (for use with LPF only)
      L = OBS_ERRORS.get_likelihood(assumed_obs_err_dist, assumed_obs_err_params)

      for t in range(T):
            #Observation
            xm = np.mean(xf, axis = -1)[:, np.newaxis]
            rmse_prior[t] = np.sqrt(np.mean((xt[:, t] - xm[:, 0])**2))
            spread[t, 0] = np.sqrt(np.mean(np.sum((xf - xm)**2, axis = -1)/(Ne - 1)))
            if saveForecastEns:
                  x_fore_ens[:, :, t] = xf
            hx = obs_operator(xf)

            hxm = np.mean(hx, axis = -1)[:, None]
            qaqcpass = np.zeros((Ny,))

            #qaqc pass
            if qc_flag:

                  for i in range(Ny):
                        d = np.abs((Y[i, t, :] - hxm[i, :])[0])
                        if d > 4 * np.sqrt(np.var(hx[i, :]) + var_y):
                              qaqcpass[i] = 1
            #Data Assimilation
            #CHECK Make DA update steps return the ensemble mean, make LPF return xmpf specifically
            match expt_flag:
                  case 0: #Deterministic EnKF
                        da_results = DA.EnSRF_update(xf, hx, Y[:, t], C, HC, var_y, inf_flag, e_flag, qaqcpass, 
                                                     infs = infs, infs_y = infs_y, var_infs = var_infs, var_infs_y = var_infs_y, gamma = gamma,
                                                     **ensrf_opts)
                        if len(da_results) == 2:
                              xa, e_flag = da_results
                        else:
                              xa, infs, infs_y, var_infs, var_infs_y, e_flag = da_results
                  case 1: #LPF
                        if lpf_rehx:
                              # h(x) of the updated particles for the obs that pass QC (rows of lpf_update's hx)
                              keep_obs = qaqcpass == 0
                              def rehx(xx, keep_obs = keep_obs):
                                    return np.arange(int(np.sum(keep_obs))), obs_operator(xx)[keep_obs]
                        else:
                              rehx = None
                        xa, e_flag = DA.lpf_update(xf, hx, Y[:, t], H, C, Nt_eff*Ne, min_res, maxiter, kddm_flag, e_flag, qaqcpass, L,
                                                   rng = lpf_rng, rehx = rehx, C_obs = C_obs, **lpf_opts)
                  case 2: # Nothing
                        xa = xf

            if e_flag != 0:
                  if pool is not None: pool.close()
                  expt.modExpt({'status': 'run DA error'})
                  return expt.getParam('status')
            
            #TODO Add parameter that controls how often statistics are stored
            
            #Store the previous analysis into the matrix
            if saveEns:
                  x_ens[:, :, t] = xa
            if saveEnsMean:
                  x_ensmean[:, t] = np.mean(xa, axis = -1)
                 
            if doSV == 1 and t % stepSV == 0:
                  #Run SV calculation  
                  #xf_sv= np.stack(pool.map(svpfunc, [xa[:, i] for i in range(Ne)]), axis = -1)
                  xf_sv, model_errors = ens_forecast(xa, forecastSV)
                  if np.any(model_errors != 0):
                        if pool is not None: pool.close()
                        warnings.warn('Model integration failed at time T = {}. Terminating Experiment'.format(t))
                        expt.modExpt({'status': 'run model error'})
                        return expt.getParam('status')
                  (sv_data['initial'][1][countSV, :, :], sv_data['evolved'][1][countSV, :, :], 
                  sv_data['energy'][1][countSV, :], sv_data['evalue'][1][countSV, :]) = MISC.calc_SV(xa, xf_sv)
                  if storeCovar != 0:
                        sv_covar['Xa'][1][countSV, :, :] = xa
                        sv_covar['Xf'][1][countSV, :, :] = xf_sv
                  countSV+=1                  
            xma = np.mean(xa, axis = -1)
            rmse[t] = np.sqrt(np.mean((xt[:, t] - xma)**2))
            spread[t, 1] = np.sqrt(np.mean(np.sum((xa - xma[:, np.newaxis])**2, axis = -1)/(Ne - 1)))

            #Model integrate forward
            #Multiprocessing
            #xf = np.stack(pool.map(pfunc, [xa[:, i] for i in range(Ne)]), axis = -1)
            xf, model_errors = ens_forecast(xa, tau)
            if np.any(model_errors != 0):
                  if pool is not None: pool.close()
                  warnings.warn('Model integration failed at time T = {}. Terminating Experiment'.format(t))
                  expt.modExpt({'status': 'run model error'})
                  return expt.getParam('status')


            #No multiprocessing: Uncomment below for no multiprocessing
            #for n in range(Ne):
            #      tmp = copy.deepcopy(xa[:, n])
            #      xf[:, n], model_error = MODELS.model(tmp, dt, tau, funcptr)
            #      if model_error != 0:
            #           expt.modExpt({'status': 'run model error'})
            #           return expt.getParam('status')

      if pool is not None: pool.close()
      # Save everything into a nice xarray format if SV calculations are on
      if doSV == 1:
            #Save everything into a netCDF here
            cdf = xr.Dataset(data_vars = sv_data, coords = sv_coords, attrs=sv_meta)
            if storeCovar != 0:
                  cdf = cdf.assign(sv_covar)
            cdf.to_netcdf('{}/SV_{}.cdf'.format(outputSV,expt.exptname), mode = 'w')

      #Output stuff
      expt.modExpt({'status': 'completed'})
      return expt.getParam('status')

