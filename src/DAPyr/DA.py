import numpy as np
import copy
from . import MISC
from . import INFLATION
import warnings
import functools

#TODO Clean up and comment inside functions

_NOIDX = np.zeros(1, dtype=np.int64)  # placeholder index arrays for the dense fused pass


def _skip_mask(uninf, Ny):
    '''Boolean array of the observations the fused pass skips (skip_uninformative).'''
    return np.zeros(Ny, dtype=np.bool_) if uninf is None else np.ascontiguousarray(uninf, dtype=np.bool_)


def EnSRF_update(xf : np.ndarray, hx : np.ndarray, 
                 y : np.ndarray, HC : np.ndarray, HCH: np.ndarray,
                 var_y : float, inf_flag:int,
                 e_flag : int, qc : np.ndarray, use_numba : bool = False, fused : bool = False,
                 sparse : bool = False, **kwargs):
    '''Performs an Ensemble Square Root Filter update based on Whitaker and Hamill (2002).
    
    Parameters
    ----------
    xf : np.ndarray
        Array of size Nx x Ne containing the ensemble members
    hx : np.ndarray
        Array of size Ny x Ne containing the ensemble members projected into obs-space
    y : np.ndarray
        Array of size Ny x 1 containing the observations at time T
    HC : np.ndarray
        Localization matrix of size Ny x Nx in state-space
    HCH : np.ndarray
        Localization matrix of size Ny x Ny in obs-space
    var_y : float
        Observation variance
    inf_flag : int
        Flag to choose what inflation scheme to choose
    e_flag : int
        Error flag
    qc : np.ndarray
        Array of length Ny repesenting quality control of observations (nonzero: failed). Failed observations are
        not assimilated and do not enter the Anderson (2009) inflation estimate (as in lpf_update).
    use_numba : bool, optional
        Serial observation loop in Python, the update of each observation in a numba kernel (MISC.ensrf_ob_nb; rows
        split across numba threads). The dot products are sequential sums over members instead of BLAS, so results
        agree with the numpy path to rounding (not bit for bit). Also selects the numba Anderson (2009) inflation
        (inf_flag 3). Default False.
    fused : bool, optional
        Whole serial observation loop in one numba function (MISC.ensrf_fused); same arithmetic as use_numba=True, so
        bit-identical to it at any number of numba threads (implies the numba Anderson inflation). Default False.
    sparse : bool, optional
        Per observation, update only the state rows with C[i] > 0 and the obs-space rows with HCH[i] > 0 (plus the
        observation's own row). Rows with rho = 0 get a zero gain, so this is the dense result, and it saves work
        only with compact-support localization (Expt loc_fn 'gc'). Default False.
    The three options use the Expt parameter names of the LPF (use_numba, fused, sparse), so one Expt setting applies
    to both filters.

    Returns
    --------
    xa : np.ndarray
        Array of size Nx x Ne representing analysis ensemble states
    e_flag : int
        Error flag after data assimilation step

    Other Parameters
    -----------------
    **kwargs
        Extra arguments to `EnSRF_update` to pass to inflation parameters. See documentation for `EnSRF_update` for a list of all possible arguments.
    '''
        
    if len(y.shape) == 1: #If Y is 1-dimensional, make it the correct dimension
        y = y[:, None]

    #Ensemble mean
    Ny = len(y[:, 0])
    Nx, Ne = xf.shape

    use_nb = use_numba or fused
    fail = np.asarray(qc).reshape(-1) != 0  # QC-failed observations: not assimilated
    if inf_flag == 3: #Anderson Inflation
        infs, infs_y = kwargs['infs'], kwargs['infs_y']
        var_infs, var_infs_y = kwargs['var_infs'], kwargs['var_infs_y']
        if np.any(fail) and not np.all(fail):  # estimate the inflation from the observations that pass QC
            ok = ~fail
            xf, infs, var_infs = INFLATION.do_Anderson2009(xf, hx[ok], y[ok], infs, var_infs, HC[ok], var_y,
                                                           use_numba=use_nb, sparse=sparse)
            hx, infs_y, var_infs_y = INFLATION.do_Anderson2009(hx, hx[ok], y[ok], infs_y, var_infs_y, HCH[ok], var_y,
                                                               use_numba=use_nb, sparse=sparse)
        else:
            xf, infs, var_infs = INFLATION.do_Anderson2009(xf, hx, y, infs, var_infs, HC, var_y,
                                                           use_numba=use_nb, sparse=sparse)
            hx, infs_y, var_infs_y = INFLATION.do_Anderson2009(hx, hx, y, infs_y, var_infs_y, HCH, var_y,
                                                               use_numba=use_nb, sparse=sparse)
    
    xm = np.mean(xf, axis = -1)[:,None]
    hxm = np.mean(hx, axis = -1)[:, None]

    xp = xf - xm #Nx x Ne
    hxp = hx - hxm # Ny x Ne
    #one obs at a time
    if e_flag !=0:
        return np.nan, e_flag
    if np.sum(qc) == Ny:
        warnings.warn('No observations pass QAQC, error_flag set to 1.')
        e_flag = 1
        return np.nan, e_flag

    if use_nb or sparse:
        HC = np.ascontiguousarray(HC, dtype=float)
        HCH = np.ascontiguousarray(HCH, dtype=float)
    if sparse:
        sptr, sidx, optr, oidx = MISC.ensrf_rows(HC, HCH)
    if use_nb:
        xm, hxm = np.ascontiguousarray(xm[:, 0]), np.ascontiguousarray(hxm[:, 0])
        xp, hxp = np.ascontiguousarray(xp, dtype=float), np.ascontiguousarray(hxp, dtype=float)
        yv = np.ascontiguousarray(y[:, 0], dtype=float)
        if not sparse:
            sptr = sidx = optr = oidx = np.zeros(1, dtype=np.int64)
        skip = np.ascontiguousarray(fail, dtype=np.bool_)
        if fused:
            MISC.ensrf_fused(xm, xp, hxm, hxp, yv, HC, HCH, float(var_y), skip, sparse, sptr, sidx, optr, oidx)
        else:
            hxo = np.empty(Ne)
            part = np.zeros((Ne + MISC.ENSRF_BS - 1) // MISC.ENSRF_BS)
            for i in range(Ny):
                if skip[i]:
                    continue
                MISC.ensrf_ob_nb(xm, xp, hxm, hxp, i, yv[i], HC, HCH, float(var_y), sparse, sptr, sidx, optr, oidx,
                                 hxo, part)
        xm = xm[:, None]
    elif sparse:
        xm, hxm = xm.copy(), hxm.copy()
        for i in range(Ny):
            if fail[i]:
                continue
            r, ro = sidx[sptr[i]:sptr[i + 1]], oidx[optr[i]:optr[i + 1]]
            d = (y[i, :] - hxm[i, :])
            hxo = hxp[i, :].copy()
            var_den = np.dot(hxo, hxo)/(Ne-1) + var_y
            beta = 1/(1 + np.sqrt(var_y/var_den))
            K = (np.dot(xp[r], hxo)/(Ne - 1))*HC[i, r]/var_den
            xm[r] = xm[r] + K[:, np.newaxis]*d[:, np.newaxis]
            xp[r] = xp[r] - beta*np.dot(K[:, np.newaxis], hxo[np.newaxis, :])
            K = (np.dot(hxp[ro], hxo)/(Ne - 1))*HCH[i, ro]/var_den
            hxm[ro] = hxm[ro] + K[:, np.newaxis]*d[:, np.newaxis]
            hxp[ro] = hxp[ro] - beta*np.dot(K[:, np.newaxis], hxo[np.newaxis, :])
    else:
        for i in range(Ny):
            if fail[i]:
                continue
            d = (y[i, :] - hxm[i, :])
            hxo = hxp[i, :]
            var_den = np.dot(hxo, hxo)/(Ne-1) + var_y
            P = np.dot(xp, hxo)/(Ne - 1)
            P = P*HC[i, :]
            K = P/var_den
            xm = xm + K[:, np.newaxis]*d[:, np.newaxis]

            beta = 1/(1 + np.sqrt(var_y/var_den))
            xp = xp - beta*np.dot(K[:, np.newaxis], hxo[np.newaxis, :])

            P = np.dot(hxp, hxo)/(Ne - 1)
            P = P*HCH[i, :]
            K = P/var_den

            hxm = hxm + K[:, np.newaxis]*d[:, np.newaxis]
            beta = 1/(1 + np.sqrt(var_y/var_den))
            hxp = hxp - beta*np.dot(K[:, np.newaxis], hxo[np.newaxis, :])

    match inf_flag:
        case 0: #Nothing
            xa_new = xm + xp # Do Nothing
        case 1: #RTPS
            gamma = kwargs['gamma']
            xa_new = INFLATION.do_RTPS(xf, xm + xp, gamma)
        case 2: #RTPP
            gamma = kwargs['gamma']
            xa_new = INFLATION.do_RTPP(xf, xm + xp, gamma)
        case _: #Anything Else
            xa_new = xm + xp # Do Nothing
    if inf_flag == 3:
        return xa_new, infs, infs_y, var_infs, var_infs_y, e_flag
    else:
        return xa_new, e_flag


def _lpf_sparse_pass(z, C, wo, Ne, Ny, Nv, epsilon, N_eff, res, beta_fn, iy1, resample_neff, rng, merge_flag,
                     n_moments, qm_moments, use_numba, diag, fast=False, abs_floors=False, uninf=None, fused=False):
    '''One LPF pass (regularization + update) restricted, per observation, to the rows with rho > 0 and the
    observation's own row. Same arithmetic as the dense pass on those rows; rows with rho = 0 are left as they are.
    fused (CF merge only): the observation loops run in MISC.lpf_fused_reg / lpf_fused_pass (same arithmetic as
    use_numba=True; equal to it to rounding). Returns (z, beta, res, omega of all rows after the last observation, ok).'''
    zo = z.copy()
    if fused:
        return _lpf_sparse_pass_fused(z, zo, C, wo, Ne, Ny, Nv, epsilon, N_eff, res, beta_fn, iy1, resample_neff, rng,
                                      n_moments, diag, abs_floors, uninf)
    rows = []
    for i in range(Ny):
        r = np.flatnonzero(C[i] > 0)
        if iy1[i] not in r:
            r = np.sort(np.append(r, iy1[i]))
        rows.append(r)
    terms = None if fast else [np.log(np.outer(C[i, rows[i]], Ne * wo[i] - 1) + 1 + epsilon) for i in range(Ny)]
    lw = np.zeros((Nv, Ne))
    for i in range(Ny):
        r = rows[i]
        if fast:
            MISC.lpf_sparse_acc_nb(lw, r, C[i, r], wo[i], epsilon)
            continue
        lw[r] -= terms[i]
        lw[r] -= np.min(lw[r], axis=1, keepdims=True)
    beta, res = beta_fn(lw, N_eff, res)
    if diag is not None:
        def _ess(a):
            w_ = np.exp(-(a - np.min(a, axis=1, keepdims=True)))
            w_ = w_ / np.sum(w_, axis=1, keepdims=True)
            return 1.0 / np.sum(w_**2, axis=1)
        diag.setdefault('beta', []).append(np.array(beta, dtype=float))
        diag.setdefault('ess_full', []).append(_ess(lw))
        diag.setdefault('ess_temp', []).append(_ess(lw * np.asarray(beta)[:, None]))
        uniq = np.full(Ny, np.nan)
        diag.setdefault('uniq', []).append(uniq)
    lw = np.zeros((Nv, Ne))
    last_acc = np.full(Nv, -1); last_merge = np.full(Nv, -1); last_any = -1
    for i in range(Ny):
        if uninf is not None and uninf[i]:
            continue
        r = rows[i]
        last_acc[r] = i
        if fast:
            zr = zo[r] if merge_flag == 1 else None
            om, zm, zv = MISC.lpf_sparse_obs_nb(lw, r, C[i, r], wo[i], epsilon, beta, zo)
        else:
            zr = zo[r]
            lw[r] -= terms[i]
            lw[r] -= np.min(lw[r], axis=1, keepdims=True)
            om = np.exp(-lw[r] * beta[r, None])
            om = om / np.sum(om, axis=1, keepdims=True)
            zm = np.sum(om * zr, axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                zv = np.sum(om * (zr - zm[:, None])**2, axis=1) / (1 - np.sum(om**2, axis=1))
            zv = np.where(np.isfinite(zv), zv, 0.0)
        if np.any(np.isnan(zm)):
            return z, beta, res, None, False
        # never resample an ob with no tempering left (beta = 0) or exactly uniform weights (roundoff-safe test)
        w = om[np.searchsorted(r, iy1[i])]
        if (not beta[iy1[i]] > 0) or np.max(w) == np.min(w) \
                or not (1 < resample_neff * Ne * np.sum(w**2)):
            continue
        ind = (MISC.systematic_sampling_nb if use_numba else MISC.systematic_sampling)(w, rng)
        if diag is not None:
            uniq[i] = len(np.unique(ind))
        loc = C[i, r] * beta[r]
        last_merge[r] = i; last_any = i
        if merge_flag == 1:
            z[r] = MISC.pf_merge_qm(z[r], zr[:, ind], loc, zm, zv, om, zr, qm_moments, abs_floors)
        elif use_numba:                                  # rows merged in place (same arithmetic as pf_merge_cf_nb)
            MISC.pf_merge_cf_rows_nbp(z, zo, r, ind, loc, zm, zv, om, n_moments, abs_floors)
        else:
            z[r] = MISC.pf_merge_cf(z[r], zr[:, ind], loc, zm, zv, om, zr, n_moments, abs_floors)
    return _lpf_sparse_pending(z, zo, lw, beta, res, last_acc, last_merge, last_any, merge_flag, qm_moments,
                               use_numba, n_moments, abs_floors)


def _lpf_sparse_pending(z, zo, lw, beta, res, last_acc, last_merge, last_any, merge_flag, qm_moments, use_numba,
                        n_moments, abs_floors):
    '''End of a sparse pass: weights of all rows after the last observation and the pending merges.'''
    omega_full = np.exp(-lw * beta[:, None]); omega_full /= np.sum(omega_full, axis=1, keepdims=True)
    # Weights of observations whose resampling was skipped (nearly uniform weights) still accumulate in lw; the dense
    # pass applies them at the next merge of ANY observation (it re-maps every row). Apply them here, once, to the rows
    # with such pending weights (accumulated after the row's last merge, and followed by a merge of some later
    # observation, as in the dense pass): a moment-matching map to their final weighted moments (loc = 0).
    pend = np.flatnonzero((last_acc > last_merge) & (last_any > last_acc))
    if len(pend) == 0:
        return z, beta, res, omega_full, True
    zm = np.sum(omega_full[pend] * zo[pend], axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        zv = np.sum(omega_full[pend] * (zo[pend] - zm[:, None])**2, axis=1) / (1 - np.sum(omega_full[pend]**2, axis=1))
    zv = np.where(np.isfinite(zv), zv, 0.0)
    loc0 = np.zeros(len(pend))
    zp = z[pend]
    if merge_flag == 1:
        z[pend] = MISC.pf_merge_qm(zp, zp.copy(), loc0, zm, zv, omega_full[pend], zo[pend], qm_moments, abs_floors)
    elif use_numba:
        z[pend] = MISC.lpf_kernels()[1](zp, zp.copy(), loc0, zm, zv, omega_full[pend], zo[pend], n_moments, abs_floors)
    else:
        z[pend] = MISC.pf_merge_cf(zp, zp.copy(), loc0, zm, zv, omega_full[pend], zo[pend], n_moments, abs_floors)
    return z, beta, res, omega_full, True


def _lpf_diag_pass(diag, lw, beta, Ny):
    '''Per-pass diagnostics (beta, ESS of the untempered and tempered localized weights); returns the uniq array.'''
    def _ess(a):
        w_ = np.exp(-(a - np.min(a, axis=1, keepdims=True)))
        w_ = w_ / np.sum(w_, axis=1, keepdims=True)
        return 1.0 / np.sum(w_**2, axis=1)
    diag.setdefault('beta', []).append(np.array(beta, dtype=float))
    diag.setdefault('ess_full', []).append(_ess(lw))
    diag.setdefault('ess_temp', []).append(_ess(lw * np.asarray(beta)[:, None]))
    uniq = np.full(Ny, np.nan)
    diag.setdefault('uniq', []).append(uniq)
    return uniq


def _lpf_sparse_pass_fused(z, zo, C, wo, Ne, Ny, Nv, epsilon, N_eff, res, beta_fn, iy1, resample_neff, rng,
                           n_moments, diag, abs_floors, uninf):
    '''_lpf_sparse_pass with use_numba=True and merge_flag 0, both observation loops in numba (MISC.lpf_fused_reg,
    MISC.lpf_fused_pass); same arithmetic and random draws, so equal to it to rounding (bit-identical on some CPUs).'''
    M = C > 0
    M[np.arange(Ny), iy1] = True                     # rows of each ob: rho > 0 plus its own row (sorted)
    ii, ridx = np.nonzero(M)
    rptr = np.searchsorted(ii, np.arange(Ny + 1))
    vv, cobs = np.nonzero(M.T)
    cptr = np.searchsorted(vv, np.arange(Nv + 1))
    A = Ne * wo - 1
    lw = MISC.lpf_fused_reg(C, A, epsilon, True, cptr, cobs)
    beta, res = beta_fn(lw, N_eff, res)
    uniq = _lpf_diag_pass(diag, lw, beta, Ny) if diag is not None else None
    lw = np.zeros((Nv, Ne))
    last_acc = np.full(Nv, -1); last_merge = np.full(Nv, -1)
    status, uq, last_any = MISC.lpf_fused_pass(z, zo, C, A, epsilon, np.ascontiguousarray(beta, dtype=float), iy1, 0,
                                               _skip_mask(uninf, Ny), True, rptr, ridx, resample_neff, n_moments, abs_floors, rng, lw,
                                               np.empty((Nv, Ne)), np.empty(Nv), np.empty(Nv), last_acc, last_merge)
    if status != 0:
        return z, beta, res, None, False
    if uniq is not None:
        uniq[:] = uq
    return _lpf_sparse_pending(z, zo, lw, beta, res, last_acc, last_merge, last_any, 0, 2, True, n_moments, abs_floors)


def lpf_update(x : np.ndarray, hx : np.ndarray,
               Y : np.ndarray,
               H : np.ndarray, C_pf : np.ndarray,
               N_eff : float,
               min_res : float, maxiter : int,
               kddm_flag : int,
               e_flag : int, qcpass : np.ndarray,
               L : functools.partial,
               n_moments : int = 4, merge_flag : int = 0, qm_moments : int = 2,
               resample_neff : float = 1.0, min_weight : float = 1e-15,
               abs_floors : bool = False,
               rng : np.random.Generator = None,
               cache_elems : int = 20_000_000,
               hx_obs : np.ndarray = None, C_obs : np.ndarray = None,
               use_numba : bool = False, diag : dict = None, sparse : bool = False,
               rehx=None, fast_sparse : bool = False, skip_uninformative : bool = True, fused : bool = False):
    '''Performs a Local Particle Filter update (Poterjoy 2016, 2022), following
    the MATLAB LPF (Oct 2026) that the DART LPF is synchronized with.

    Observations are assimilated one at a time. Every state variable and every
    observation prior carries localized log-weights accumulated over the
    observations processed so far. These are tempered with regularization
    coefficients beta, chosen per variable so that the tempered weights keep an
    effective ensemble size of N_eff. For each observation, particles are drawn by
    systematic resampling from its tempered weights and merged with the current
    particles using the tempered localization beta*rho; the merge matches the
    first four moments of the weighted marginal (Cornish-Fisher), or the whole
    marginal (rank quantile mapping). Model- and observation-space particles are
    updated by the same steps. The remaining residual 1 - sum(beta) is
    assimilated in further passes (tempering) until it is used up or maxiter
    passes have run.

    Parameters
    ----------
    x : np.ndarray
        Array of size Nx x Ne containing the ensemble members
    hx : np.ndarray
        Array of size Ny x Ne containing the ensemble members projected into obs-space
    Y : np.ndarray
        Array of size Ny x 1 containing the observations at time T
    H : np.ndarray
        Array of size Ny x Nx representing the measurement operator
    C_pf : np.ndarray
        Localization matrix of size Ny x Nx in state-space
    N_eff : float
        Target effective ensemble size (number of particles, not a fraction)
    min_res : float
        Fraction of each observation's information that is not assimilated
        (residual left after tempering; 0 assimilates everything)
    maxiter : int
        Maximum number of tempering passes (1 = single pass)
    kddm_flag : int
        1 to map particles with kernel density distribution mapping after each pass
    e_flag : int
        Error flag
    qcpass : np.ndarray
        Array of length Ny repesenting quality control of observations (1 = rejected)
    L : functools.partial
        Callable likelihood function L(y, hx). The first argument is a vector of scalar observations, and the second argument is the model state projected into observation space.
        If L has an attribute neg_log (as the likelihoods from OBS_ERRORS.get_likelihood do), L.neg_log(y, hx)
        is used for the negative log-likelihood, which avoids underflow for particles far from the observation.
    n_moments : int, optional
        Moments fitted by the Cornish-Fisher merge: 2 (mean, variance), 3 (+ skewness)
        or 4 (+ kurtosis). Default 4.
    merge_flag : int, optional
        0 = moment-matching (Cornish-Fisher) merge, 1 = rank quantile-mapping merge. Default 0.
    qm_moments : int, optional
        With merge_flag = 1, adjustment after quantile mapping: 2 = exact posterior mean
        and variance, 1 = mean only, 0 = none. Default 2.
    resample_neff : float, optional
        An observation is resampled and merged only when the effective ensemble size of
        its tempered weights is below resample_neff*Ne; otherwise nearby variables only
        accumulate its weights. Default 1.0: merge unless the weights are uniform.
        An observation with no tempering left in a pass (beta = 0), or with exactly
        uniform weights, is never resampled or merged.
    min_weight : float, optional
        Weight floor: each observation's likelihood is tempered so that no normalized
        weight falls below min_weight/Ne. 0 turns it off. Default 1e-15.
    abs_floors : bool, optional
        False (default): the merges' zero-spread tests, target variance floor and
        skewness/kurtosis gates are relative to each variable's mean/spread (DART
        pf_abs_floors = .false.). True: the old absolute values (1e-12, 1e-5), meant
        for O(1) variables.
    rng : np.random.Generator, optional
        Random number generator for resampling. Default: a new unseeded generator.
    cache_elems : int, optional
        The localized log-weight terms of all observations (Ny x (Nx+Ny) x Ne values)
        are kept between the regularization and update passes when they number at
        most cache_elems (default 2e7, 160 MB); otherwise they are recomputed.
        Results are the same either way.
    hx_obs : np.ndarray, optional
        For observations whose likelihood needs more than one obs-space quantity
        per particle (e.g. a conditional mean and variance): hx then has Nh >= Ny
        rows, and hx_obs (length Nh) gives the observation each row belongs to.
        L.neg_log(Y, hx) must then return an Ny x Ne array from the full Nh x Ne
        block. Each row is localized like its observation, and the resampling
        weights of observation i are those of its first row. Requires no QC
        rejections. Default None: one row per observation (hx is Ny x Ne).
    C_obs : np.ndarray, optional
        Ny x Ny localization between observations. Default None: C_pf @ H.T.
    use_numba : bool, optional
        Use the numba kernels for the per-observation weights, moments and the
        Cornish-Fisher merge (merge_flag 0). Same arithmetic; results agree with the
        default numpy path to rounding. Default False.
    fast_sparse : bool, optional
        With sparse: fused numba kernels (rows split across numba threads) for the per-observation weight
        accumulation, tempered weights and moments of the sparse pass. Same arithmetic as the numpy lines, so results
        agree to rounding only (not bit-identical). Default False.
    fused : bool, optional
        Run each tempering pass in two numba functions (MISC.lpf_fused_reg for the regularization log-weights,
        MISC.lpf_fused_pass for the whole serial observation loop: weights, resampling test, systematic resampling,
        CF merge), with the rows split across numba threads inside each observation. Same arithmetic and the same
        random draws as use_numba=True, so the result equals it to rounding at any number of numba threads
        (bit-identical on some CPUs, e.g. Apple M1; ~1e-9 relative per update on x86, and cycled runs can then drift
        apart chaotically or diverge after a flipped resampling decision); dense
        or sparse. Not used with merge_flag = 1 (quantile mapping) or Ne > MISC.PW_MAX_N (7000), which run the
        per-observation loop (use_numba as given). With sparse, takes precedence over fast_sparse. Default False.
    sparse : bool, optional
        Work only on the variables (state and obs-space rows) with a non-zero localization weight for each
        observation, plus the observation's own row: localized log-weight terms, tempered weights, posterior moments
        and the merge. Default False (dense: every observation re-maps every variable, which for variables with zero
        localization re-applies the moment-matching merge toward their current weighted moments). With rho = 1
        everywhere both paths are the bootstrap PF.
    skip_uninformative : bool, optional
        True (default): an observation whose own likelihood weights are exactly
        uniform (e.g. a masked or withheld observation, neg_log = 0) is skipped
        in the update pass: no weight accumulation, no resampling, no merge. Its
        localized term is a constant, removed by the log-weight normalization,
        so only resampling noise is avoided; the test on the accumulated weights
        misses such observations when neighbours have already changed their
        row's weights. False: the old behaviour.
    diag : dict, optional
        If given, filled with diagnostics (no effect on the result or the random stream); also 'res_obs' (Ny:
        likelihood fraction left unassimilated per observation after the last pass) and 'hx_final' (final obs-space rows).
        'passes' (number of passes) and, per pass, lists of 'beta' (Nv regularization
        coefficients), 'ess_full' (Nv effective ensemble sizes of the untempered
        localized weights of all observations), 'ess_temp' (the same, tempered by beta),
        and 'uniq' (Ny: distinct particles drawn for each observation, NaN where
        resampling was skipped). Rows Nx: of the Nv-vectors are the obs-space rows.
    rehx : callable, optional
        Recompute obs-space rows from the updated state before each pass after the first
        (MATLAB/JEDI 'recompute hofx'): rehx(x) -> (rows, vals), rows = indices into the
        rows of hx used in the update (those that pass QC; with hx_obs, all rows) that are
        deterministic functions of x, vals = (len(rows), Ne) new values. Other rows keep
        being merged. Without tempering (one pass) it is never called. Default None
        (obs-space rows merged like state rows); runDA passes one by default (Expt
        parameter rehx).

    Returns
    --------
    xa : np.ndarray
        Array of size Nx x Ne representing analysis ensemble states
    e_flag : int
        Error flag after data assimilation step
    '''
    if e_flag != 0:
        return np.nan, e_flag

    if np.sum(qcpass) == len(Y):
        warnings.warn('No observations pass QAQC, error_flag set to 1.')
        e_flag = 1
        return np.nan, e_flag

    if np.any(np.isnan(x)):
        e_flag = 1
        return np.nan, e_flag

    if rng is None:
        rng = np.random.default_rng()

    Y = np.asarray(Y)
    if Y.ndim == 1:
        Y = Y[:, None]
    hx = np.atleast_2d(hx)

    Nx, Ne = x.shape
    if C_obs is not None:
        HCH = np.asarray(C_obs)
    else:
        # C_pf @ H.T; when H only selects state variables (one 1 per row, rest 0), the same values by indexing
        # (exact: each product is rho*1 plus zeros) instead of an Ny x Nx x Ny matmul
        Hd = np.asarray(H)
        nz = Hd != 0
        if Hd.ndim == 2 and np.all(np.sum(nz, axis=1) == 1) and np.all(Hd[nz] == 1):
            HCH = np.ascontiguousarray(C_pf[:, np.argmax(nz, axis=1)])
        else:
            HCH = np.matmul(C_pf, H.T)

    keep = (qcpass == 0)
    if hx_obs is None:
        Y = Y[keep, :]
        hx = hx[keep, :]
        HC = C_pf[keep, :]
        HCH = HCH[keep, :][:, keep]
        Ny = len(Y)
        hx_obs = np.arange(Ny)
    else:
        if not np.all(keep):
            raise ValueError('lpf_update: QC rejection is not supported with hx_obs')
        hx_obs = np.asarray(hx_obs)
        if np.any(np.diff(hx_obs) < 0) or set(hx_obs.tolist()) != set(range(len(Y))):
            raise ValueError('lpf_update: hx_obs must be sorted and cover every observation')
        HC = C_pf
        HCH = HCH[:, hx_obs]  # Ny x Nh: each hx row localized like its observation
        Ny = len(Y)
    Nh = hx.shape[0]

    # Stack model- and obs-space particles; rows ix are x, rows iy are hx
    ix = np.arange(Nx)
    iy = np.arange(Nx, Nx + Nh)
    iy1 = Nx + np.searchsorted(hx_obs, np.arange(Ny)) if Nh != Ny else iy  # first row of each obs
    z = np.vstack([x, hx]).astype(float)
    C = np.hstack([HC, HCH])  # localization between each obs and each row of z
    Nv = Nx + Nh

    epsilon = 1e-30  # added inside the logs of the localized weights
    res = np.ones(Nv) - min_res

    max_res = 1.0
    niter = 0
    while max_res > 0 and min_res < 1:
        niter += 1
        if rehx is not None and niter > 1:
            rows_, vals_ = rehx(z[ix])
            z[iy[np.asarray(rows_)]] = vals_
        zo = z.copy()

        # Obs-space likelihood weights, tempered so that no normalized weight
        # falls below min_weight/Ne
        if hasattr(L, 'neg_log'):
            d = L.neg_log(Y, zo[iy, :])
        else:
            d = -np.log(np.maximum(L(Y, zo[iy, :]), np.finfo(float).tiny))
        d = d - np.min(d, axis=1, keepdims=True)
        wo = np.exp(-d)
        if min_weight > 0:
            # floor check for all obs at once; bisection only where it is needed
            ws = np.sum(wo, axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                ok = (ws > 0) & (np.min(wo, axis=1) / ws > min_weight / Ne)
            for i in np.where(~ok)[0]:
                wo[i] = np.exp(-d[i] * MISC.find_obs_infl(d[i], min_weight / Ne))
        wo = wo / np.sum(wo, axis=1, keepdims=True)
        if np.any(np.isnan(wo)):
            e_flag = 1
            return np.nan, e_flag
        # observations with exactly uniform likelihood weights carry no information
        uninf = np.all(wo == wo[:, :1], axis=1) if skip_uninformative else None

        # Localized log-weight terms log((Ne*w - 1)*rho + 1) for each obs; kept
        # from the regularization pass for the update pass when they fit in memory
        def logw_term(i):
            return np.log(np.outer(C[i], Ne * wo[i] - 1) + 1 + epsilon)
        use_fused = fused and merge_flag == 0 and Ne <= MISC.PW_MAX_N
        cache = [] if (Ny * Nv * Ne <= cache_elems and not use_fused) else None
        if sparse:
            return_sparse = _lpf_sparse_pass(z, C, wo, Ne, Ny, Nv, epsilon, N_eff, res, beta_fn=MISC.get_reg,
                                              iy1=iy1, resample_neff=resample_neff, rng=rng, merge_flag=merge_flag,
                                              n_moments=n_moments, qm_moments=qm_moments, use_numba=use_numba, diag=diag,
                                              fast=fast_sparse, abs_floors=abs_floors, uninf=uninf, fused=use_fused)
            z, beta, res, omega_full, ok = return_sparse
            if not ok:
                e_flag = 1
                return np.nan, e_flag
            if kddm_flag == 1 and Ny > 0:
                z = MISC.kddm_rows(z, zo, omega_full, abs_floors=abs_floors)
            max_res = np.max(res[iy]) if Ny > 0 else 0.0
            if diag is not None:
                diag['passes'] = niter
            if niter == maxiter:
                break
            continue

        # Regularization coefficients from the log-weights of all observations
        if use_fused:
            A = Ne * wo - 1
            lw = MISC.lpf_fused_reg(C, A, epsilon, False, _NOIDX, _NOIDX)
        else:
            lw = np.zeros((Nv, Ne))
            for i in range(Ny):
                term = logw_term(i)
                if cache is not None:
                    cache.append(term)
                lw -= term
                lw -= np.min(lw, axis=1, keepdims=True)
        beta, res = MISC.get_reg(lw, N_eff, res)
        if diag is not None:
            uniq = _lpf_diag_pass(diag, lw, beta, Ny)

        if use_fused:
            z = np.ascontiguousarray(z)
            omega = np.empty((Nv, Ne))
            status, uq, _ = MISC.lpf_fused_pass(z, zo, C, A, epsilon, np.ascontiguousarray(beta, dtype=float), iy1,
                                                Nx, _skip_mask(uninf, Ny), False, _NOIDX, _NOIDX, resample_neff, n_moments, abs_floors, rng,
                                                np.zeros((Nv, Ne)), omega, np.empty(Nv), np.empty(Nv), _NOIDX, _NOIDX)
            if status != 0:
                e_flag = 1
                return np.nan, e_flag
            if diag is not None:
                uniq[:] = uq
            if kddm_flag == 1 and Ny > 0 and not (uninf is not None and np.all(uninf)):
                z = MISC.kddm_rows(z, zo, omega, abs_floors=abs_floors)
            max_res = np.max(res[iy]) if Ny > 0 else 0.0
            if diag is not None:
                diag['passes'] = niter
            if niter == maxiter:
                break
            continue

        # Update pass: tempered weights and posterior moments after each observation
        # depend only on the particles at the start of the pass (zo)
        lw = np.zeros((Nv, Ne))
        if use_numba:
            _wts_nb, _cf_nb = MISC.lpf_kernels()
        omega = None
        for i in range(Ny):
            if uninf is not None and uninf[i]:
                continue
            if use_numba:
                omega, zm, zv = _wts_nb(lw, cache[i] if cache is not None else logw_term(i),
                                                        beta, zo)
            else:
                lw -= cache[i] if cache is not None else logw_term(i)
                lw -= np.min(lw, axis=1, keepdims=True)
                omega = np.exp(-lw * beta[:, None])
                omega = omega / np.sum(omega, axis=1, keepdims=True)
                zm = np.sum(omega * zo, axis=1)
                with np.errstate(divide='ignore', invalid='ignore'):
                    zv = np.sum(omega * (zo - zm[:, None])**2, axis=1) / (1 - np.sum(omega**2, axis=1))
                zv = np.where(np.isfinite(zv), zv, 0.0)

            if np.any(np.isnan(zm[ix])):
                e_flag = 1
                return np.nan, e_flag

            # Skip resampling and merging if few particles would be removed. An ob
            # with no tempering left (beta = 0) or exactly uniform weights is never
            # resampled: Ne*sum(w^2) of uniform weights can round to just above 1.
            w = omega[iy1[i]]
            if (not beta[iy1[i]] > 0) or np.max(w) == np.min(w) \
                    or not (1 < resample_neff * Ne * np.sum(w**2)):
                continue

            ind = MISC.systematic_sampling(w, rng)
            if diag is not None:
                uniq[i] = len(np.unique(ind))
            loc = C[i] * beta
            if merge_flag == 1:
                z = MISC.pf_merge_qm(z, zo[:, ind], loc, zm, zv, omega, zo, qm_moments, abs_floors)
            elif use_numba:
                z = _cf_nb(z, zo[:, ind], loc, zm, zv, omega, zo, n_moments, abs_floors)
            else:
                z = MISC.pf_merge_cf(z, zo[:, ind], loc, zm, zv, omega, zo, n_moments, abs_floors)

        # KDDM with the weights after the last observation (uniform if all were uninformative)
        if kddm_flag == 1 and Ny > 0 and omega is not None:
            z = MISC.kddm_rows(z, zo, omega, abs_floors=abs_floors)

        max_res = np.max(res[iy]) if Ny > 0 else 0.0
        if diag is not None:
            diag['passes'] = niter
        if niter == maxiter:
            break

    xa = z[ix, :]
    if np.any(~np.isfinite(xa)):
        e_flag = 1
        return np.nan, e_flag
    if diag is not None:
        # likelihood fraction left unassimilated for each observation (its own obs-space row) and the final obs-space
        # rows, for callers that post-process the update; no effect on the result
        diag['res_obs'] = np.array(res[iy1], dtype=float)
        diag['hx_final'] = z[iy, :].copy()
    return xa, e_flag
