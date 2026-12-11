Configuring an Experiment
==============================

.. autoclass:: DAPyr::Expt
      :class-doc-from: class
      :members:

Configurable Parameters
-----------------------

basicParams
^^^^^^^^^^^^
Parameters in the *basicParams* attribute store information that define the basic structure of the experiment, such as how long to run the experiment for, how many ensemble members to run, and what data assimilation method to use. 

.. list-table::
   :header-rows: 1

   * - Paramter
     - Default
     - Description
   * - `T`
     - 100
     - Total number of time steps in experiment
   * - `dt`
     - Model Specific
     - Model time step increment
   * - `Ne`
     - 10
     - Number of ensemble members
   * - `expt_flag`
     - 0
     - Flag to select which Data Assimilation method to use
            | 0: EnSRF 
            | 1: Local Particle Filter  
            | 2: No Data Assimilation 
   * - `seed`
     - -1
     - Seed for random number generator. Set to -1 to turn off.


obsParams
^^^^^^^^^^^^^^^

The *obsParams* attribute stores all parameters relating to the observations to assimilation, from what measurement operator to use to prescribing observation error. Additionally, the *obsParam* attribute stores parameters relating to configuring the data assimilation methods.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - `h_flag`
     - 0
     - Flag to select measurement operator to use
               | 0: Linear (Hx = x) 
               | 1: Quadratic (Hx = x^2)
               | 2: Logarithmic (Hx = log(abs(x)))
               | 3: QG winds (u, v computed from the PV state; `model_flag` 3 only)
   * - `tau`
     - 1
     - Number of cycles between data assimilation cycles
   * - `obf`
     - 1
     - Observation spatial frequency. Spacing between assimilated observations
   * - `obb`
     - 0
     - Observation buffer. Initial number of observations to skip, used to simulate large spatial gaps in observation coverage.
   * - `obf_x`, `obf_y`
     - 1, 1
     - QG (`model_flag` 3): observe every `obf_x`-th / `obf_y`-th grid point in x / y (`obf`, `obb` are not used)
   * - `obs_layers`
     - (0, 1)
     - QG: observed layers (0 upper, 1 lower)
   * - `obs_vars`
     - ('u', 'v')
     - QG, `h_flag` 3: observed wind components (observations ordered component-major)
   * - `include_background`
     - True
     - QG, `h_flag` 3: add the background flow U of each layer to u
   * - `localize`
     - 1
     - Whether to turn on localization. 0 is off, 1 is on.
   * - `roi`
     - 0.005
     - Localization radius of influence (L63/L96/L05; distances in fractions of the domain). Gaussian: exp(-d^2/(4 roi)); with `loc_fn` 'gc': Gaspari-Cohn half-width (zero beyond 2 roi)
   * - `roi_x`, `roi_y`, `roi_z`
     - 50000, 50000, 1250
     - QG: localization radii (m) in x, y (periodic) and between layers (layer distance = mean layer thickness, 1250 m with the default layers): Gaussian standard deviations, or Gaspari-Cohn half-widths with `loc_fn` 'gc' (GC of the scaled distance sqrt((dx/roi_x)^2 + (dy/roi_y)^2 + (dz/roi_z)^2) with half-width 1, zero beyond 2 roi). QG winds are O(0.01-0.1) m/s with the default parameters: set the observation error `sigma` accordingly (e.g. 0.01), not the default 1
   * - `loc_fn`
     - 'gauss'
     - Localization function: 'gauss' (Gaussian) or 'gc' (Gaspari and Cohn 1999, 5th-order piecewise rational, compact support; as DART comp_cov_factor)
   * - `true_obs_err_dist`
     - 0
     - Flag to select observation error distribution to generate observations with (see :doc:`sample_errors <../refguide/obserrs>` )
               | 0: Gaussian 
               | 1: State-dependent Gaussian
   * - `true_obs_err_params`
     - {'mu': 0, 'sigma' : 1}
     - Parameters for observation error distribution associated with *true_obs_err_dist*
   * - `assumed_obs_err_dist`
     - 0
     - Flag to specify likelihood functions for observations given model states. (see :doc:`get_likelihood <../refguide/obserrs>` )
               | 0: Gaussian 
               | 1: State-dependent Gaussian
   * - `assumed_obs_err_params`
     - {'mu': 0, 'sigma' : 1}
     - Parameters for observation error distribution associated with *assumed_obs_err_dist*


**Kalman Filter Parameters**

Below are all parameters directly configuring the ensemble square root filter.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - `inf_flag`
     - 0
     - Flag to select inflation method to apply
         | 0 : No Inflation
         | 1 : Relaxation to Prior Perturbation (RTPP)
         | 2 : Relaxation to Prior Spread (RTPS)
         | 3 : Adaptive Inflation
   * - `gamma`
     - 0.30
     - Inflation parameter for RTPP and RTPS.
   * - `init_infs`
     - 0.80
     - Sets the initial value for the mean and variance of the distribution of the inflation parameter for adaptive inflation

For the adaptive inflation technique, while the `init_infs` parameter controls the inital distribution for inflation, the vector of inflation values and their variances can be accessed via the `infs` and `var_infs` parameter.

**Local Particle Filter Parameters**

Below are all parameters directly configuring the local particle filter.
  
.. list-table::
   :header-rows: 1
   
   * - Parameter
     - Default
     - Description
   * - `kddm_flag`
     - 0
     - Kernel density distribution mapping after each LPF pass. 0 is off, 1 is on
   * - `min_res`
     - 0.0
     - Fraction of each observation's information left unassimilated by the tempering (0 assimilates everything)
   * - `maxiter`
     - 1
     - Maximum number of LPF passes (1 = single pass; > 1 = tempered LPF, which stops once the residuals are used up)
   * - `Nt_eff`
     - 0.4
     - Target effective ensemble size for tempering, as a fraction of `Ne`. Each variable's tempering coefficient is the largest that keeps the effective ensemble size at or above `Nt_eff*Ne`
   * - `n_moments`
     - 4
     - Moments fitted by the Cornish-Fisher merge: 2 (mean, variance), 3 (+ skewness) or 4 (+ kurtosis)
   * - `merge_flag`
     - 0
     - Merge method. 0 is moment matching (Cornish-Fisher), 1 is rank quantile mapping onto the weighted posterior
   * - `qm_moments`
     - 2
     - With `merge_flag` 1, adjustment after quantile mapping: 2 exact posterior mean and variance, 1 mean only, 0 none
   * - `resample_neff`
     - 0.98
     - An observation is resampled and merged only when the effective ensemble size of its tempered weights is below `resample_neff*Ne`; 1.0 merges unless the weights are uniform
   * - `min_weight`
     - 1e-15
     - Weight floor: each observation's likelihood is tempered so that no normalized weight falls below `min_weight/Ne`. 0 is off

modelParams
^^^^^^^^^^^^^

The *modelParams* attribute stores parameters configuring the chosen model for the experimenting. Inside the *modelParams* dictionary is another dictionary, `model_params`, which separately stores the parameters for tuning model physics.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - `model_flag`
     - 0
     - Flag to select model to use
         | 0 : Lorenz (1963)
         | 1 : Lorenz (1996)
         | 2 : Lorenz (2005)
         | 3 : Two-layer quasi-geostrophic model (pyqg-jax; optional dependencies, ``pip install "DAPyr[qg]"``). Default `dt` 14400 s.
   * - `model_params`
     - See :ref:`Model Parameters <modelparams>`
     - Configuration of parameters that drive each Lorenz model.

.. _modelparams:

**Model Parameters**

.. list-table::
   :header-rows: 1

   * - Model
     - Parameter
     - Default
   * - Lorenz (1963)
     - s
     - 10
   * - 
     - r
     - 28
   * - 
     - b
     - 8/3
   * - Lorenz (1996)
     - F
     - 8
   * - Lorenz (2005)
     - l05_F
     - 15
   * - 
     - l05_Fe
     - 15
   * - 
     - l05_K
     - 32
   * - 
     - l05_I
     - 12
   * - 
     - l05_b
     - 10.0
   * - 
     - l05_c
     - 2.5
   * - QG
     - qg_nx, qg_ny, qg_L, qg_W
     - 64, None (= qg_nx), 1e6, None (= qg_L)
   * - 
     - qg_rek, qg_filterfac, qg_f, qg_g, qg_beta
     - 5.787e-7, 23.6, None, 9.81, 1.5e-11
   * - 
     - qg_rd, qg_delta, qg_H1, qg_U1, qg_U2
     - 15000, 0.25, 500, 0.025, 0.0
   * - 
     - qg_precision, qg_spinup
     - 'double', 7500 (model steps from the random initial PV fields; truth and members spun up independently)

miscParams
^^^^^^^^^^^

The *miscParams* attribute stores all parameters relating to experiment output, as well as other miscellaneous features.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - `output_dir`
     - './'
     - The default file path for saving the experiment
   * - `numPool`
     - 8
     - Number of subprocesses to spawn when conducting model integration and model spin-up
   * - `saveEns`
     - 0
     - Should the analysis ensemble state be stored each time step in `x_ens`. 0 is False, 1 is True.
   * - `saveEnsMean`
     - 1
     - Should the analysis ensemble mean state be stored each time in `x_ensmean`. 0 is False, 1 is True.
   * - `saveForecastEns`
     - 0
     - Should the forecast ensemble stae be stored each time step in `x_fore_ens`. 0 is False, 1 is True.
   
**Singular Vector Parameters**

.. list-table::
   :header-rows: 1

   * - Parameter
     - Default
     - Description
   * - `doSV``
     - 0
     - Should singular vectors be calculated according to `Whitaker and Hamill (2002) <https://journals.ametsoc.org/view/journals/mwre/131/8/_2559.1.xml>`_
   * - `stepSV`
     - 1
     - Number of time steps to skip between SV calculations
   * - `forecastSV`
     - 4
     - Optimization time interval
   * - outputSV
     - `output_dir`
     - Output directory for SV calculation files
   * - storeCovar
     - 0 
     - Flag to determine whether to store the analysis and forecast SV ensemble states. 0 is False, 1 is True




