import numpy as np
import warnings

def calc_SV(xa, xf):
      Nx, Ne = xa.shape
      sqrt_Ne = np.sqrt(1/(Ne - 1))
      xma = np.mean(xa, axis = 1)
      xmf = np.mean(xf, axis = 1)
      xpa, xpf = sqrt_Ne*(xa - xma[:, np.newaxis]), sqrt_Ne*(xf - xmf[:, np.newaxis])
      vals, vecs = np.linalg.eigh(np.matmul(xpf.T, xpf))
      val_sort = vals.argsort()[::-1]
      vals = vals[val_sort]
      vecs = vecs[:, val_sort]
      SVe = np.matmul(xpf, vecs)
      SVi = np.matmul(xpa, vecs)
      energy = np.sum(SVe*SVe, axis = 0)/np.sum(SVi*SVi, axis = 0)
      return SVi, SVe, energy, vals


def gaspari_cohn(z, c):
      '''Gaspari & Cohn (1999) compactly supported 5th-order piecewise rational
      correlation function, eq. (4.10), with half-width c (support 2c). Same
      definition as DART's comp_cov_factor (cov_cutoff_mod.f90): with r = |z|/c,

            r <= 1:     ((( -r/4 + 1/2) r + 5/8) r - 5/3) r^2 + 1
            1 < r < 2:  (((( r/12 - 1/2) r + 5/8) r + 5/3) r - 5) r + 4 - 2/(3r)
            r >= 2:     0

      so gc(0) = 1, gc(c) = 5/24 and gc(z) = 0 for |z| >= 2c.

      Parameters
      ----------
      z : array_like
            Distances (any shape, same units as c)
      c : float
            Half-width (> 0)

      Returns
      -------
      np.ndarray of the shape of z
      '''
      if not c > 0:
            raise ValueError(f'gaspari_cohn: half-width c must be > 0, got {c}')
      z = np.abs(np.asarray(z, dtype=float))
      r = z / c
      out = np.zeros_like(r)
      inner = z <= c
      outer = (z > c) & (z < 2 * c)
      ri = r[inner]
      out[inner] = (((-0.25 * ri + 0.5) * ri + 0.625) * ri - 5.0 / 3.0) * ri**2 + 1.0
      ro = r[outer]
      out[outer] = ((((ro / 12.0 - 0.5) * ro + 0.625) * ro + 5.0 / 3.0) * ro - 5.0) * ro + 4.0 - 2.0 / (3.0 * ro)
      return out


def create_periodic(sigma, m, dx, loc_fn='gauss'):
      '''Periodic m x m localization matrix of a 1-D domain of m points with spacing dx
      (the models use dx = 1/m, i.e. distances in fractions of the domain).

      loc_fn 'gauss' (default): exp(-d^2/(4 sigma)), d = periodic distance * dx (sigma is a
      variance-like radius; 0.005 with dx = 1/40 gives an e-folding distance of 5.7 points).
      loc_fn 'gc': Gaspari-Cohn (gaspari_cohn) with half-width sigma in the units of d
      (support 2 sigma; sigma = 0.1 with dx = 1/40 is a half-width of 4 points). The GC
      function matched to the Gaussian (same curvature at 0) has half-width sqrt(20 sigma_gauss/3).
      '''
      if loc_fn not in ('gauss', 'gc'):
            raise ValueError(f"loc_fn must be 'gauss' or 'gc', got {loc_fn}")
      if m % 2 == 0: #Even
            cx = m/2
            x = np.concatenate([np.arange(0, cx), np.arange(cx, 0, -1), np.arange(0, cx), np.arange(cx, 0, -1)])
      else: #Odd
            cx = np.floor(m/2)
            x = np.concatenate([np.arange(0, cx+1), np.arange(cx, 0, -1), np.arange(0, cx+1), np.arange(cx, 0, -1)])
      if loc_fn == 'gc':
            wlc = gaspari_cohn(dx*x, sigma)
      else:
            wlc = np.exp(-((dx*(x))**2)/(2*sigma*2))
      B = np.zeros((m, m))
      for i in range(m):
            B[i, :] = wlc[m - i:2*m - i]
      B = np.where(B < 0, 0, B)
      return B


def gaussian_L(x, y, r):
    return np.exp(-(y - x)**2 / (2 * r)).item()


# ---------------------------------------------------------------------------
# Local particle filter helpers (ported from the MATLAB LPF, Oct 2026)
# ---------------------------------------------------------------------------

def _neff_at(c, beta):
    '''Effective ensemble size of the weights exp(-beta*c); 0 if they all underflow.'''
    w = np.exp(-c * beta)
    sw = np.sum(w)
    if sw > 0:
        w = w / sw
        return 1.0 / np.sum(w * w)
    return 0.0


def find_beta(c, Neff):
    '''Tempering coefficient beta in [0, 1] for which the weights exp(-beta*c)
    have an effective ensemble size of Neff.

    Newton's method on Neff(beta) - Neff, safeguarded by a bisection bracket.
    Returns 1 if the untempered weights already meet the target, and 0 (with a
    warning) if the search misses the target.

    Parameters
    ----------
    c : np.ndarray
        Negative log-weights (length Ne)
    Neff : float
        Target effective ensemble size

    Returns
    -------
    beta : float
    '''
    Ne = len(c)
    tol = 1e-8

    Neff_init = _neff_at(c, 1.0)
    if Neff_init >= Neff and np.sum(np.exp(-c)) > 0:
        return 1.0

    # Bracket [ks, ke], initial guess interpolated between Neff(0) = Ne and Neff(1)
    ks, ke = 0.0, 1.0
    beta = 0.5
    if Ne > Neff_init:
        guess = (Ne - Neff) / (Ne - Neff_init)
        if ks < guess < ke:
            beta = guess

    for _ in range(20):
        w = np.exp(-c * beta)
        sw = np.sum(w)
        if sw == 0:
            beta = 0.5 * (ks + ke)  # extreme underflow
            continue
        w = w / sw
        w_sq = w * w
        S2 = np.sum(w_sq)
        Nf = 1.0 / S2
        f = Nf - Neff

        if abs(ke - ks) < tol:
            break

        if f > 0:
            ks = beta  # Neff above target: beta can grow
        else:
            ke = beta  # Neff below target: beta must shrink

        # Newton step with dNeff/dbeta = 2*Nf^2*(sum(w^2 c) - sum(w c)*S2)
        dN = 2.0 * Nf * Nf * (np.sum(w_sq * c) - np.sum(w * c) * S2)
        beta_new = beta - f / dN if dN < 0 else -1.0
        if beta_new <= ks or beta_new >= ke:
            beta = 0.5 * (ks + ke)
        else:
            beta = beta_new

    Nf = _neff_at(c, beta)
    if Nf <= Neff - 1 or np.isnan(Nf):
        warnings.warn(f'find_beta: Neff is {Nf} but target is {Neff}; beta set to 0')
        beta = 0.0
    return beta


def get_reg(lw, Neff, res):
    '''Regularization (tempering) coefficients for the localized weights.

    For each variable j, beta[j] gives the tempered weights exp(-beta[j]*lw[j, :])
    an effective ensemble size of Neff. beta is capped by the remaining residual,
    which is reduced by the amount used. Variables with no residual left get beta = 0.

    Parameters
    ----------
    lw : np.ndarray
        Localized negative log-weights from all observations (Nv x Ne)
    Neff : float
        Target effective ensemble size
    res : np.ndarray
        Remaining residual for each variable (Nv,); updated in place

    Returns
    -------
    beta : np.ndarray (Nv,)
    res : np.ndarray (Nv,)
    '''
    beta = np.zeros(lw.shape[0])
    act = np.where(res > 0)[0]
    if len(act) == 0:
        return beta, res
    b = find_beta_rows(lw[act], Neff)
    r = res[act]
    cap = r < b
    beta[act] = np.where(cap, r, b)
    res[act] = np.where(cap, 0.0, r - b)
    return beta, res


def find_beta_rows(c, Neff):
    '''find_beta applied to every row of c at once (same safeguarded Newton
    iteration, carried out for all rows together).

    Parameters
    ----------
    c : np.ndarray
        Negative log-weights (Nr x Ne)
    Neff : float
        Target effective ensemble size

    Returns
    -------
    beta : np.ndarray (Nr,)
    '''
    Nr, Ne = c.shape
    tol = 1e-8

    def neff_at(cc, bb):
        w = np.exp(-cc * bb[:, None])
        sw = np.sum(w, axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            w = w / sw[:, None]
            nf = 1.0 / np.sum(w * w, axis=1)
        return np.where(sw > 0, nf, 0.0), sw

    beta = np.ones(Nr)
    Neff_init, sw1 = neff_at(c, np.ones(Nr))
    todo = ~((Neff_init >= Neff) & (sw1 > 0))
    idx = np.where(todo)[0]
    if len(idx) == 0:
        return beta

    cc = c[idx]
    ni = Neff_init[idx]
    ks = np.zeros(len(idx))
    ke = np.ones(len(idx))
    bt = np.full(len(idx), 0.5)
    with np.errstate(divide='ignore', invalid='ignore'):
        guess = (Ne - Neff) / (Ne - ni)
    ok = (Ne > ni) & (guess > ks) & (guess < ke)
    bt[ok] = guess[ok]

    live = np.ones(len(idx), dtype=bool)
    for _ in range(20):
        r = np.where(live)[0]
        if len(r) == 0:
            break
        cr = cc[r]
        w = np.exp(-cr * bt[r, None])
        sw = np.sum(w, axis=1)
        under = sw == 0
        if np.any(under):  # extreme underflow: bisect
            ru = r[under]
            bt[ru] = 0.5 * (ks[ru] + ke[ru])
            keep = ~under
            r, cr, w, sw = r[keep], cr[keep], w[keep], sw[keep]
            if len(r) == 0:
                continue
        w = w / sw[:, None]
        w_sq = w * w
        S2 = np.sum(w_sq, axis=1)
        Nf = 1.0 / S2
        f = Nf - Neff

        done = np.abs(ke[r] - ks[r]) < tol
        live[r[done]] = False
        go = ~done
        r, cr, w, w_sq, S2, Nf, f = r[go], cr[go], w[go], w_sq[go], S2[go], Nf[go], f[go]
        if len(r) == 0:
            continue

        pos = f > 0
        ks[r[pos]] = bt[r[pos]]
        ke[r[~pos]] = bt[r[~pos]]

        dN = 2.0 * Nf * Nf * (np.sum(w_sq * cr, axis=1) - np.sum(w * cr, axis=1) * S2)
        with np.errstate(divide='ignore', invalid='ignore'):
            bnew = np.where(dN < 0, bt[r] - f / dN, -1.0)
        bis = (bnew <= ks[r]) | (bnew >= ke[r])
        bt[r] = np.where(bis, 0.5 * (ks[r] + ke[r]), bnew)

    Nf, _ = neff_at(cc, bt)
    bad = (Nf <= Neff - 1) | np.isnan(Nf)
    if np.any(bad):
        warnings.warn(f'find_beta: {np.sum(bad)} rows missed the Neff target {Neff}; beta set to 0')
        bt[bad] = 0.0
    beta[idx] = bt
    return beta


def find_obs_infl(d, minwt):
    '''Tempering factor in [0, 1] so that the smallest normalized weight of
    exp(-k*d) is not below minwt (bisection). Returns 1 if already satisfied.

    Parameters
    ----------
    d : np.ndarray
        Negative log-likelihoods of the particles (length Ne)
    minwt : float
        Minimum allowed normalized weight
    '''
    def min_weight(k):
        w = np.exp(-d * k)
        return np.min(w / np.sum(w))

    w = np.exp(-d)
    ws = np.sum(w)
    if ws > 0 and np.min(w / ws) > minwt:
        return 1.0

    ks, ke = 0.0, 1.0
    fks, fke = min_weight(ks) - minwt, min_weight(ke) - minwt
    km = 0.5
    for _ in range(1000):
        km = 0.5 * (ks + ke)
        fkm = min_weight(km) - minwt
        if abs(fke - fks) < minwt:
            break
        if fkm * fks > 0:
            ks, fks = km, fkm
        else:
            ke, fke = km, fkm
    return km


def systematic_sampling(w, rng):
    '''Systematic resampling that keeps surviving particles in place.

    Draws Ne indices by systematic resampling (one uniform offset, then Ne
    equally spaced points on the cumulative weights). Each particle drawn at
    least once keeps its own slot; the extra copies are shuffled into the slots
    of particles that were not drawn, which avoids sequential index bias.

    Parameters
    ----------
    w : np.ndarray
        Normalized particle weights (length Ne)
    rng : np.random.Generator

    Returns
    -------
    ind : np.ndarray of int (length Ne)
    '''
    Ne = len(w)
    cw = np.cumsum(w)
    cw[-1] = 1.01  # every point lands in a bin
    u = (rng.random() + np.arange(Ne)) / Ne
    draw = np.searchsorted(cw, u, side='right')  # = number of cw <= u (0-based index)

    seen = np.zeros(Ne, dtype=bool)
    first = np.zeros(Ne, dtype=bool)
    for k in range(Ne):
        if not seen[draw[k]]:
            seen[draw[k]] = True
            first[k] = True
    ind = np.zeros(Ne, dtype=int)
    ind[seen] = np.where(seen)[0]
    extra = draw[~first]
    ind[~seen] = extra[rng.permutation(len(extra))]
    return ind


def wkurt(d, w=None):
    '''Excess kurtosis from weighted samples, with the fourth central moment and
    the squared variance both bias-corrected for the weights.

    Parameters
    ----------
    d : np.ndarray
        Deviations from the (weighted) mean (Nv x Ne)
    w : np.ndarray or None
        Normalized weights (Nv x Ne); None for equal weights

    Returns
    -------
    k : np.ndarray (Nv,)
        Excess kurtosis; NaN where the estimate is ill-conditioned
    '''
    d2 = d * d
    if w is None:
        Ne = d.shape[1]
        V2 = 1.0 / Ne
        V3 = V2 / Ne
        V4 = V3 / Ne
        m2 = np.sum(d2, axis=1) / Ne
        m4 = np.sum(d2 * d2, axis=1) / Ne
    else:
        w2 = w * w
        V2 = np.sum(w2, axis=1)
        V3 = np.sum(w2 * w, axis=1)
        V4 = np.sum(w2 * w2, axis=1)
        m2 = np.sum(w * d2, axis=1)
        m4 = np.sum(w * d2 * d2, axis=1)

    a1 = 1 - 4 * V2 + 6 * V3 - 3 * V4
    a2 = 6 * V2 - 6 * V3 - 9 * V2**2 + 9 * V4
    b1 = V2 - 2 * V3 + V4
    b2 = 1 - 3 * V2 + 2 * V3 + 3 * V2**2 - 3 * V4
    det = a1 * b2 - a2 * b1
    with np.errstate(divide='ignore', invalid='ignore'):
        mu4 = (b2 * m4 - a2 * m2**2) / det
        mu22 = (-b1 * m4 + a1 * m2**2) / det
        k = mu4 / mu22 - 3
    k = np.where((det > 1e-12) & (mu22 > 0), k, np.nan)
    return k


def pf_merge_cf(x, xs, loc, xmpf, var_a, w, xo, nmom=4, abs_floors=False):
    '''Merge resampled and current particles, then fit up to four moments of the
    weighted posterior with a Cornish-Fisher mapping.

    The resampled and current perturbations about the posterior mean are blended
    with the localization weights. Each variable is then standardized and mapped by

        z + dS/6 (z^2 - 1) + dK/24 (z^3 - 3z) - dS^2/36 (2z^3 - 5z)

    where dS and dK are the target-minus-particle skewness and excess kurtosis,
    each shrunk by its sampling reliability d^2/(d^2 + v) and clipped to keep the
    map close to monotone. The result is rescaled to the posterior mean and
    variance, so nmom = 2 is plain moment matching.

    Parameters
    ----------
    x : np.ndarray
        Current particles (Nv x Ne)
    xs : np.ndarray
        Resampled particles (Nv x Ne)
    loc : np.ndarray
        Localization weight for each variable (Nv,)
    xmpf : np.ndarray
        Posterior mean (Nv,)
    var_a : np.ndarray
        Posterior variance (Nv,)
    w : np.ndarray
        Normalized posterior weights of xo (Nv x Ne)
    xo : np.ndarray
        Particles the weights refer to (Nv x Ne)
    nmom : int
        Number of moments to fit: 2, 3 or 4
    abs_floors : bool
        False (default): the zero-spread test, the target variance floor and the
        skewness/kurtosis gates are relative to each variable's mean/spread (as
        DART pf_abs_floors = .false.). True: the old absolute values 1e-12
        (spread test, variance floor, i.e. a target std of at least 1e-6) and
        1e-5 (gates), meant for O(1) variables.

    Returns
    -------
    xa : np.ndarray (Nv x Ne)
    '''
    Ne = x.shape[1]
    xmpf = xmpf[:, None]
    loc = loc[:, None]
    xs_p = xs - xmpf
    xa = loc * xs_p + (1 - loc) * (x - xmpf)

    # Standardize the blended particles
    mu_p = np.mean(xa, axis=1, keepdims=True)
    dx_p = xa - mu_p
    sig_p = np.sqrt(np.sum(dx_p**2, axis=1, keepdims=True) / (Ne - 1))
    if abs_floors:
        tol_p = 1e-12
        sig_p = np.maximum(sig_p, 1e-12)
        z = dx_p / sig_p
        sig_t = np.sqrt(np.maximum(var_a, 1e-12))[:, None]
        gate = 1e-5
    else:
        # zero-spread test relative to the variable's scale; no variance floor
        tol_p = 1e-12 * np.maximum(np.maximum(np.abs(xmpf), np.sqrt(np.maximum(var_a, 0.0))[:, None]),
                                   np.finfo(float).tiny)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(sig_p > tol_p, dx_p / sig_p, 0.0)
        sig_t = np.sqrt(np.maximum(var_a, 0.0))[:, None]
        gate = 1e-5 * sig_p

    if nmom >= 3:
        dx_t = xo - xmpf
        w2 = w * w
        s2 = np.sum(w2, axis=1, keepdims=True)
        s3 = np.sum(w2 * w, axis=1, keepdims=True)
        wd2 = w * dx_t * dx_t
        z2 = z * z
        max_z = np.max(np.abs(z), axis=1, keepdims=True)
        max_z[max_z < 1e-6] = 1.0

        # Skewness: target (weighted, bias-corrected) minus particles (G1)
        denom3 = 1 - 3 * s2 + 2 * s3
        with np.errstate(divide='ignore', invalid='ignore'):
            skew_t = (np.sum(wd2 * dx_t, axis=1, keepdims=True) / denom3) / sig_t**3
        skew_t = np.where((sig_t > gate) & (denom3 > 1e-4), skew_t, 0.0)
        skew_p = np.sum(z2 * z, axis=1, keepdims=True) * Ne / ((Ne - 1) * (Ne - 2))
        neff = 1.0 / s2
        dS = skew_t - skew_p
        dS = dS * dS**2 / (dS**2 + 6.0 / neff + 6.0 / Ne)  # reliability shrinkage
        lim = 2.85 / max_z
        dS = np.clip(dS, -lim, lim)
        zn = z + (dS / 6) * (z2 - 1)

        if nmom >= 4:
            kurt_p = wkurt(dx_p)[:, None]
            kurt_t = wkurt(dx_t, w)[:, None]
            undef = ~np.isfinite(kurt_t) | ~np.isfinite(kurt_p) | ~(sig_t > gate)
            kurt_t[undef] = 0.0
            kurt_p[undef] = 0.0
            dK = kurt_t - kurt_p
            dK = dK * dK**2 / (dK**2 + 24.0 / neff + 24.0 / Ne)
            lim = 4.0 / (max_z * max_z)
            dK = np.clip(dK, -lim, lim)
            z3 = z2 * z
            zn = zn + (dK / 24) * (z3 - 3 * z) - (dS * dS / 36) * (2 * z3 - 5 * z)

        # Re-standardize so the first two moments are exact
        zn = zn - np.mean(zn, axis=1, keepdims=True)
        sz = np.sqrt(np.sum(zn**2, axis=1, keepdims=True) / (Ne - 1))
        with np.errstate(divide='ignore', invalid='ignore'):
            z = zn / sz
        z[(sz <= 1e-12)[:, 0], :] = 0.0

    xa = xmpf + sig_t * z

    # Where the spread is zero (or the result is not finite), use the resampled particle
    bad = ~np.isfinite(xa) | np.broadcast_to(sig_p <= tol_p, xa.shape)
    if np.any(bad):
        xa[bad] = xs[bad]
    return xa


def pf_merge_qm(x, xs, loc, xmpf, var_a, w, xo, qm_moments=2, abs_floors=False):
    '''Merge by rank quantile mapping (alternative to pf_merge_cf).

    The resampled and current particles are blended as in pf_merge_cf; the blend
    only supplies the ranks. The particle of rank k gets the quantile (k - 1/2)/Ne
    of the weighted target distribution of xo: knots at the sorted xo with
    mid-point cumulative weights, linear between knots, plus a tail on each side
    of width sqrt(5)*sqrt(2)*Neff^(-1/5)*sigma (Neff of the weights, sigma the
    target standard deviation).

    Parameters
    ----------
    x, xs, loc, xmpf, var_a, w, xo : see pf_merge_cf
    qm_moments : int
        Adjustment after mapping: 2 = exact posterior mean and variance,
        1 = mean only, 0 = none
    abs_floors : bool
        False (default): no target variance floor and a zero-spread test
        relative to the mapped mean (DART pf_update_qm). True: the old absolute
        values (variance floor 1e-12, spread test 1e-12).

    Returns
    -------
    xa : np.ndarray (Nv x Ne)
    '''
    Nv, Ne = x.shape
    b = loc[:, None] * (xs - xmpf[:, None]) + (1 - loc[:, None]) * (x - xmpf[:, None])
    ordb = np.argsort(b, axis=1, kind='stable')

    ordo = np.argsort(xo, axis=1, kind='stable')
    xk = np.take_along_axis(xo, ordo, axis=1)
    wk = np.take_along_axis(w, ordo, axis=1)
    Pk = np.cumsum(wk, axis=1) - wk / 2
    sig = np.sqrt(np.maximum(var_a, 1e-12 if abs_floors else 0.0))
    neff = 1.0 / np.sum(w * w, axis=1)
    r = np.sqrt(5) * np.sqrt(2) * neff**(-0.2) * sig
    X = np.hstack([xk[:, :1] - r[:, None], xk, xk[:, -1:] + r[:, None]])
    P = np.hstack([np.zeros((Nv, 1)), Pk, np.ones((Nv, 1))])

    q = (np.arange(1, Ne + 1) - 0.5) / Ne
    xq = np.empty((Nv, Ne))
    for j in range(Nv):
        # inverse CDF; P is nondecreasing, interp handles flat steps by taking the right knot
        idx = np.clip(np.searchsorted(P[j], q, side='right') - 1, 0, Ne)
        p1, p2 = P[j, idx], P[j, idx + 1]
        f = np.clip((q - p1) / np.maximum(p2 - p1, 1e-300), 0.0, 1.0)
        xq[j] = X[j, idx] + f * (X[j, idx + 1] - X[j, idx])

    xa = np.empty((Nv, Ne))
    np.put_along_axis(xa, ordb, xq, axis=1)

    mu = np.mean(xa, axis=1, keepdims=True)
    sd = np.sqrt(np.sum((xa - mu)**2, axis=1, keepdims=True) / (Ne - 1))
    if abs_floors:
        tol_p = 1e-12
    else:
        tol_p = 1e-12 * np.maximum(np.abs(mu), np.finfo(float).tiny)
    if qm_moments == 2:
        with np.errstate(divide='ignore', invalid='ignore'):
            xa = xmpf[:, None] + (xa - mu) * (sig[:, None] / np.maximum(sd, tol_p))
    elif qm_moments == 1:
        xa = xa - mu + xmpf[:, None]

    bad = ~np.isfinite(xa) | np.broadcast_to(sd <= tol_p, xa.shape)
    if np.any(bad):
        xa[bad] = xs[bad]
    return xa


def kddm(x, xo, w, abs_floors=False):
    '''Kernel density distribution mapping (KDDM) for one variable.

    Maps the particles x onto the weighted posterior distribution of xo by
    matching quantiles: each particle's quantile under a kernel estimate of the
    current particles is mapped through the inverse of a kernel estimate of the
    weighted posterior CDF. The kernel CDF uses the algebraic sigmoid
    z/sqrt(1+z^2) in place of erf, with bandwidth sqrt(2)*std(x)*Ne^(-1/5).

    Parameters
    ----------
    x : np.ndarray
        Particles to map (length Ne)
    xo : np.ndarray
        Particles defining the posterior (length Ne)
    w : np.ndarray
        Posterior weights of xo (length Ne)
    abs_floors : bool
        False (default): the floor on std(x) for the bandwidth is relative,
        1e-12*max(|mean(x)|, std(xo)). True: the old absolute floor 1e-12.

    Returns
    -------
    xa : np.ndarray (length Ne)
    '''
    Ne = len(w)
    srt = np.argsort(xo, kind='stable')
    xd = xo[srt]
    w_sort = w[srt]

    if abs_floors:
        prior_std = max(np.std(x, ddof=1), 1e-12)
        bw_scale = 1.0 / max(np.sqrt(2) * prior_std * Ne**(-0.2), 1e-15)
    else:
        scale = max(abs(np.mean(x)), np.std(xo, ddof=1), np.finfo(float).tiny)
        prior_std = max(np.std(x, ddof=1), 1e-12 * scale)
        bw_scale = 1.0 / max(np.sqrt(2) * prior_std * Ne**(-0.2), np.finfo(float).tiny)

    Z = (x[:, None] - x[None, :]) * bw_scale
    qf = 0.5 + 0.5 * np.sum(Z / np.sqrt(1.0 + Z * Z), axis=1) / Ne

    Z = (xd[None, :] - xd[:, None]) * bw_scale  # Z[k, j] = xd[j] - xd[k]
    cdf = 0.5 + 0.5 * (w_sort @ (Z / np.sqrt(1.0 + Z * Z)))

    cdf_u, iu = np.unique(cdf, return_index=True)
    xd_u = xd[iu]
    if len(cdf_u) < 2:
        return np.full(Ne, xd_u[0])

    # linear interpolation with linear extrapolation (MATLAB interp1 'extrap')
    xa = np.interp(qf, cdf_u, xd_u)
    lo = qf < cdf_u[0]
    hi = qf > cdf_u[-1]
    if np.any(lo):
        s = (xd_u[1] - xd_u[0]) / (cdf_u[1] - cdf_u[0])
        xa[lo] = xd_u[0] + s * (qf[lo] - cdf_u[0])
    if np.any(hi):
        s = (xd_u[-1] - xd_u[-2]) / (cdf_u[-1] - cdf_u[-2])
        xa[hi] = xd_u[-1] + s * (qf[hi] - cdf_u[-1])
    return xa


def kddm_rows(x, xo, w, max_elems=4_000_000, abs_floors=False):
    '''kddm applied to every row of x at once (rows processed in chunks so the
    kernel arrays stay below max_elems elements).

    Parameters
    ----------
    x : np.ndarray
        Particles to map (Nv x Ne)
    xo : np.ndarray
        Particles defining the posterior (Nv x Ne)
    w : np.ndarray
        Posterior weights of xo (Nv x Ne)
    abs_floors : bool
        See kddm.

    Returns
    -------
    xa : np.ndarray (Nv x Ne)
    '''
    Nv, Ne = x.shape
    xa = np.empty((Nv, Ne))
    step = max(1, max_elems // (Ne * Ne))
    for j0 in range(0, Nv, step):
        sl = slice(j0, min(Nv, j0 + step))
        xc, xoc, wc = x[sl], xo[sl], w[sl]
        srt = np.argsort(xoc, axis=1, kind='stable')
        xd = np.take_along_axis(xoc, srt, axis=1)
        ws = np.take_along_axis(wc, srt, axis=1)

        if abs_floors:
            prior_std = np.maximum(np.std(xc, axis=1, ddof=1), 1e-12)
            bw = (1.0 / np.maximum(np.sqrt(2) * prior_std * Ne**(-0.2), 1e-15))[:, None, None]
        else:
            scale = np.maximum(np.maximum(np.abs(np.mean(xc, axis=1)), np.std(xoc, axis=1, ddof=1)),
                               np.finfo(float).tiny)
            prior_std = np.maximum(np.std(xc, axis=1, ddof=1), 1e-12 * scale)
            bw = (1.0 / np.maximum(np.sqrt(2) * prior_std * Ne**(-0.2), np.finfo(float).tiny))[:, None, None]

        Z = (xc[:, :, None] - xc[:, None, :]) * bw
        qf = 0.5 + 0.5 * np.sum(Z / np.sqrt(1.0 + Z * Z), axis=2) / Ne

        Z = (xd[:, None, :] - xd[:, :, None]) * bw  # Z[r, k, j] = xd[j] - xd[k]
        cdf = 0.5 + 0.5 * np.einsum('rk,rkj->rj', ws, Z / np.sqrt(1.0 + Z * Z))

        for r in range(xc.shape[0]):
            xa[j0 + r] = _kddm_interp(qf[r], cdf[r], xd[r], Ne)
    return xa


def _kddm_interp(qf, cdf, xd, Ne):
    '''Inverse of the kernel CDF (as in kddm): unique CDF values, linear
    interpolation with linear extrapolation.'''
    cdf_u, iu = np.unique(cdf, return_index=True)
    xd_u = xd[iu]
    if len(cdf_u) < 2:
        return np.full(Ne, xd_u[0])
    xa = np.interp(qf, cdf_u, xd_u)
    lo = qf < cdf_u[0]
    hi = qf > cdf_u[-1]
    if np.any(lo):
        s = (xd_u[1] - xd_u[0]) / (cdf_u[1] - cdf_u[0])
        xa[lo] = xd_u[0] + s * (qf[lo] - cdf_u[0])
    if np.any(hi):
        s = (xd_u[-1] - xd_u[-2]) / (cdf_u[-1] - cdf_u[-2])
        xa[hi] = xd_u[-1] + s * (qf[hi] - cdf_u[-1])
    return xa


# ---------------------------------------------------------------------------
# numba versions of the per-observation LPF kernels (same arithmetic, row by row);
# used when lpf_update(..., use_numba=True). Results agree with the numpy path to
# rounding (summation order), so they are opt-in to keep earlier runs reproducible.
# ---------------------------------------------------------------------------
import numba as _nb

_TINY = np.finfo(float).tiny


@_nb.njit(cache=True)
def _wkurt_row(d, w, weighted):
    Ne = d.shape[0]
    if weighted:
        V2 = 0.0; V3 = 0.0; V4 = 0.0; m2 = 0.0; m4 = 0.0
        for j in range(Ne):
            w2 = w[j] * w[j]
            V2 += w2; V3 += w2 * w[j]; V4 += w2 * w2
            d2 = d[j] * d[j]
            m2 += w[j] * d2; m4 += w[j] * d2 * d2
    else:
        V2 = 1.0 / Ne; V3 = V2 / Ne; V4 = V3 / Ne
        m2 = 0.0; m4 = 0.0
        for j in range(Ne):
            d2 = d[j] * d[j]
            m2 += d2; m4 += d2 * d2
        m2 /= Ne; m4 /= Ne
    a1 = 1 - 4 * V2 + 6 * V3 - 3 * V4
    a2 = 6 * V2 - 6 * V3 - 9 * V2**2 + 9 * V4
    b1 = V2 - 2 * V3 + V4
    b2 = 1 - 3 * V2 + 2 * V3 + 3 * V2**2 - 3 * V4
    det = a1 * b2 - a2 * b1
    if not (det > 1e-12):
        return np.nan
    mu4 = (b2 * m4 - a2 * m2**2) / det
    mu22 = (-b1 * m4 + a1 * m2**2) / det
    if not (mu22 > 0):
        return np.nan
    return mu4 / mu22 - 3


@_nb.njit(cache=True)
def pf_merge_cf_nb(x, xs, loc, xmpf, var_a, w, xo, nmom, abs_floors=False):
    '''numba version of pf_merge_cf (same arguments and result).'''
    Nv, Ne = x.shape
    out = np.empty((Nv, Ne))
    xa = np.empty(Ne); z = np.empty(Ne); zn = np.empty(Ne); dxt = np.empty(Ne)
    for v in range(Nv):
        L = loc[v]; m = xmpf[v]
        for j in range(Ne):
            xa[j] = L * (xs[v, j] - m) + (1 - L) * (x[v, j] - m)
        mu_p = 0.0
        for j in range(Ne):
            mu_p += xa[j]
        mu_p /= Ne
        ss = 0.0
        for j in range(Ne):
            xa[j] -= mu_p
            ss += xa[j] * xa[j]
        sig_p = np.sqrt(ss / (Ne - 1))
        if abs_floors:
            tol_p = 1e-12
            sig_p = max(sig_p, 1e-12)
            sig_t = np.sqrt(max(var_a[v], 1e-12))
            gate = 1e-5
        else:   # relative to the variable's scale (as pf_merge_cf)
            tol_p = 1e-12 * max(max(abs(m), np.sqrt(max(var_a[v], 0.0))), _TINY)
            sig_t = np.sqrt(max(var_a[v], 0.0))
            gate = 1e-5 * sig_p
        for j in range(Ne):
            z[j] = xa[j] / sig_p if sig_p > tol_p else 0.0
        if nmom >= 3:
            s2 = 0.0; s3 = 0.0; m3t = 0.0; maxz = 0.0; sk = 0.0
            for j in range(Ne):
                dxt[j] = xo[v, j] - m
                w2 = w[v, j] * w[v, j]
                s2 += w2; s3 += w2 * w[v, j]
                m3t += w[v, j] * dxt[j] * dxt[j] * dxt[j]
                az = abs(z[j])
                if az > maxz:
                    maxz = az
                sk += z[j] * z[j] * z[j]
            if maxz < 1e-6:
                maxz = 1.0
            denom3 = 1 - 3 * s2 + 2 * s3
            if (sig_t > gate) and (denom3 > 1e-4):
                skew_t = (m3t / denom3) / sig_t**3
            else:
                skew_t = 0.0
            skew_p = sk * Ne / ((Ne - 1) * (Ne - 2))
            neff = 1.0 / s2
            dS = skew_t - skew_p
            dS = dS * dS**2 / (dS**2 + 6.0 / neff + 6.0 / Ne)
            lim = 2.85 / maxz
            dS = min(max(dS, -lim), lim)
            for j in range(Ne):
                zn[j] = z[j] + (dS / 6) * (z[j] * z[j] - 1)
            if nmom >= 4:
                kp = _wkurt_row(xa, xa, False)
                kt = _wkurt_row(dxt, w[v], True)
                if not (np.isfinite(kt) and np.isfinite(kp) and sig_t > gate):
                    kt = 0.0; kp = 0.0
                dK = kt - kp
                dK = dK * dK**2 / (dK**2 + 24.0 / neff + 24.0 / Ne)
                lim = 4.0 / (maxz * maxz)
                dK = min(max(dK, -lim), lim)
                for j in range(Ne):
                    z3 = z[j] * z[j] * z[j]
                    zn[j] += (dK / 24) * (z3 - 3 * z[j]) - (dS * dS / 36) * (2 * z3 - 5 * z[j])
            mz = 0.0
            for j in range(Ne):
                mz += zn[j]
            mz /= Ne
            sz = 0.0
            for j in range(Ne):
                zn[j] -= mz
                sz += zn[j] * zn[j]
            sz = np.sqrt(sz / (Ne - 1))
            for j in range(Ne):
                z[j] = zn[j] / sz if sz > 1e-12 else 0.0
        for j in range(Ne):
            val = m + sig_t * z[j]
            if (not np.isfinite(val)) or sig_p <= tol_p:
                val = xs[v, j]
            out[v, j] = val
    return out


@_nb.njit(cache=True, parallel=True)
def pf_merge_cf_nbp(x, xs, loc, xmpf, var_a, w, xo, nmom, abs_floors=False):
    '''pf_merge_cf_nb with the rows split across numba threads (prange); same per-row arithmetic, so the
    result is bit-identical to pf_merge_cf_nb.'''
    Nv, Ne = x.shape
    out = np.empty((Nv, Ne))
    for v in _nb.prange(Nv):
        xa = np.empty(Ne); z = np.empty(Ne); zn = np.empty(Ne); dxt = np.empty(Ne)
        L = loc[v]; m = xmpf[v]
        for j in range(Ne):
            xa[j] = L * (xs[v, j] - m) + (1 - L) * (x[v, j] - m)
        mu_p = 0.0
        for j in range(Ne):
            mu_p += xa[j]
        mu_p /= Ne
        ss = 0.0
        for j in range(Ne):
            xa[j] -= mu_p
            ss += xa[j] * xa[j]
        sig_p = np.sqrt(ss / (Ne - 1))
        if abs_floors:
            tol_p = 1e-12
            sig_p = max(sig_p, 1e-12)
            sig_t = np.sqrt(max(var_a[v], 1e-12))
            gate = 1e-5
        else:   # relative to the variable's scale (as pf_merge_cf)
            tol_p = 1e-12 * max(max(abs(m), np.sqrt(max(var_a[v], 0.0))), _TINY)
            sig_t = np.sqrt(max(var_a[v], 0.0))
            gate = 1e-5 * sig_p
        for j in range(Ne):
            z[j] = xa[j] / sig_p if sig_p > tol_p else 0.0
        if nmom >= 3:
            s2 = 0.0; s3 = 0.0; m3t = 0.0; maxz = 0.0; sk = 0.0
            for j in range(Ne):
                dxt[j] = xo[v, j] - m
                w2 = w[v, j] * w[v, j]
                s2 += w2; s3 += w2 * w[v, j]
                m3t += w[v, j] * dxt[j] * dxt[j] * dxt[j]
                az = abs(z[j])
                if az > maxz:
                    maxz = az
                sk += z[j] * z[j] * z[j]
            if maxz < 1e-6:
                maxz = 1.0
            denom3 = 1 - 3 * s2 + 2 * s3
            if (sig_t > gate) and (denom3 > 1e-4):
                skew_t = (m3t / denom3) / sig_t**3
            else:
                skew_t = 0.0
            skew_p = sk * Ne / ((Ne - 1) * (Ne - 2))
            neff = 1.0 / s2
            dS = skew_t - skew_p
            dS = dS * dS**2 / (dS**2 + 6.0 / neff + 6.0 / Ne)
            lim = 2.85 / maxz
            dS = min(max(dS, -lim), lim)
            for j in range(Ne):
                zn[j] = z[j] + (dS / 6) * (z[j] * z[j] - 1)
            if nmom >= 4:
                kp = _wkurt_row(xa, xa, False)
                kt = _wkurt_row(dxt, w[v], True)
                if not (np.isfinite(kt) and np.isfinite(kp) and sig_t > gate):
                    kt = 0.0; kp = 0.0
                dK = kt - kp
                dK = dK * dK**2 / (dK**2 + 24.0 / neff + 24.0 / Ne)
                lim = 4.0 / (maxz * maxz)
                dK = min(max(dK, -lim), lim)
                for j in range(Ne):
                    z3 = z[j] * z[j] * z[j]
                    zn[j] += (dK / 24) * (z3 - 3 * z[j]) - (dS * dS / 36) * (2 * z3 - 5 * z[j])
            mz = 0.0
            for j in range(Ne):
                mz += zn[j]
            mz /= Ne
            sz = 0.0
            for j in range(Ne):
                zn[j] -= mz
                sz += zn[j] * zn[j]
            sz = np.sqrt(sz / (Ne - 1))
            for j in range(Ne):
                z[j] = zn[j] / sz if sz > 1e-12 else 0.0
        for j in range(Ne):
            val = m + sig_t * z[j]
            if (not np.isfinite(val)) or sig_p <= tol_p:
                val = xs[v, j]
            out[v, j] = val
    return out


@_nb.njit(cache=True, parallel=True)
def pf_merge_cf_rows_nbp(zt, zo, r, ind, loc, xmpf, var_a, w, nmom, abs_floors=False):
    '''pf_merge_cf_nbp on rows r of the full arrays, in place: x = zt[r], xs = zo[r][:, ind], xo = zo[r]; loc, xmpf,
    var_a, w per row of r. Same per-row arithmetic as pf_merge_cf_nb without the row copies (bit-identical).'''
    Ne = zt.shape[1]
    for a in _nb.prange(r.shape[0]):
        rv = r[a]
        xa = np.empty(Ne); z = np.empty(Ne); zn = np.empty(Ne); dxt = np.empty(Ne)
        L = loc[a]; m = xmpf[a]
        for j in range(Ne):
            xa[j] = L * (zo[rv, ind[j]] - m) + (1 - L) * (zt[rv, j] - m)
        mu_p = 0.0
        for j in range(Ne):
            mu_p += xa[j]
        mu_p /= Ne
        ss = 0.0
        for j in range(Ne):
            xa[j] -= mu_p
            ss += xa[j] * xa[j]
        sig_p = np.sqrt(ss / (Ne - 1))
        if abs_floors:
            tol_p = 1e-12
            sig_p = max(sig_p, 1e-12)
            sig_t = np.sqrt(max(var_a[a], 1e-12))
            gate = 1e-5
        else:   # relative to the variable's scale (as pf_merge_cf)
            tol_p = 1e-12 * max(max(abs(m), np.sqrt(max(var_a[a], 0.0))), _TINY)
            sig_t = np.sqrt(max(var_a[a], 0.0))
            gate = 1e-5 * sig_p
        for j in range(Ne):
            z[j] = xa[j] / sig_p if sig_p > tol_p else 0.0
        if nmom >= 3:
            s2 = 0.0; s3 = 0.0; m3t = 0.0; maxz = 0.0; sk = 0.0
            for j in range(Ne):
                dxt[j] = zo[rv, j] - m
                w2 = w[a, j] * w[a, j]
                s2 += w2; s3 += w2 * w[a, j]
                m3t += w[a, j] * dxt[j] * dxt[j] * dxt[j]
                az = abs(z[j])
                if az > maxz:
                    maxz = az
                sk += z[j] * z[j] * z[j]
            if maxz < 1e-6:
                maxz = 1.0
            denom3 = 1 - 3 * s2 + 2 * s3
            if (sig_t > gate) and (denom3 > 1e-4):
                skew_t = (m3t / denom3) / sig_t**3
            else:
                skew_t = 0.0
            skew_p = sk * Ne / ((Ne - 1) * (Ne - 2))
            neff = 1.0 / s2
            dS = skew_t - skew_p
            dS = dS * dS**2 / (dS**2 + 6.0 / neff + 6.0 / Ne)
            lim = 2.85 / maxz
            dS = min(max(dS, -lim), lim)
            for j in range(Ne):
                zn[j] = z[j] + (dS / 6) * (z[j] * z[j] - 1)
            if nmom >= 4:
                kp = _wkurt_row(xa, xa, False)
                kt = _wkurt_row(dxt, w[a], True)
                if not (np.isfinite(kt) and np.isfinite(kp) and sig_t > gate):
                    kt = 0.0; kp = 0.0
                dK = kt - kp
                dK = dK * dK**2 / (dK**2 + 24.0 / neff + 24.0 / Ne)
                lim = 4.0 / (maxz * maxz)
                dK = min(max(dK, -lim), lim)
                for j in range(Ne):
                    z3 = z[j] * z[j] * z[j]
                    zn[j] += (dK / 24) * (z3 - 3 * z[j]) - (dS * dS / 36) * (2 * z3 - 5 * z[j])
            mz = 0.0
            for j in range(Ne):
                mz += zn[j]
            mz /= Ne
            sz = 0.0
            for j in range(Ne):
                zn[j] -= mz
                sz += zn[j] * zn[j]
            sz = np.sqrt(sz / (Ne - 1))
            for j in range(Ne):
                z[j] = zn[j] / sz if sz > 1e-12 else 0.0
        for j in range(Ne):
            val = m + sig_t * z[j]
            if (not np.isfinite(val)) or sig_p <= tol_p:
                val = zo[rv, ind[j]]
            zt[rv, j] = val


@_nb.njit(cache=True)
def lpf_obs_weights_nb(lw, term, beta, zo):
    '''In place: lw -= term, then each row shifted so its minimum is 0. Returns the
    tempered normalized weights omega = exp(-lw*beta), the weighted means zm and the
    bias-corrected weighted variances zv (0 where undefined) of zo.'''
    Nv, Ne = lw.shape
    omega = np.empty((Nv, Ne)); zm = np.empty(Nv); zv = np.empty(Nv)
    for v in range(Nv):
        mn = np.inf
        for j in range(Ne):
            lw[v, j] -= term[v, j]
            if lw[v, j] < mn:
                mn = lw[v, j]
        tot = 0.0
        for j in range(Ne):
            lw[v, j] -= mn
            omega[v, j] = np.exp(-lw[v, j] * beta[v])
            tot += omega[v, j]
        m = 0.0; s2 = 0.0
        for j in range(Ne):
            omega[v, j] /= tot
            m += omega[v, j] * zo[v, j]
            s2 += omega[v, j] * omega[v, j]
        var = 0.0
        for j in range(Ne):
            var += omega[v, j] * (zo[v, j] - m) ** 2
        zm[v] = m
        den = 1 - s2
        zv[v] = var / den if (den != 0 and np.isfinite(var / den)) else 0.0
    return omega, zm, zv


@_nb.njit(cache=True, parallel=True)
def lpf_obs_weights_nbp(lw, term, beta, zo):
    '''lpf_obs_weights_nb with the rows split across numba threads (prange; bit-identical). In place: lw -= term, then each row shifted so its minimum is 0. Returns the
    tempered normalized weights omega = exp(-lw*beta), the weighted means zm and the
    bias-corrected weighted variances zv (0 where undefined) of zo.'''
    Nv, Ne = lw.shape
    omega = np.empty((Nv, Ne)); zm = np.empty(Nv); zv = np.empty(Nv)
    for v in _nb.prange(Nv):
        mn = np.inf
        for j in range(Ne):
            lw[v, j] -= term[v, j]
            if lw[v, j] < mn:
                mn = lw[v, j]
        tot = 0.0
        for j in range(Ne):
            lw[v, j] -= mn
            omega[v, j] = np.exp(-lw[v, j] * beta[v])
            tot += omega[v, j]
        m = 0.0; s2 = 0.0
        for j in range(Ne):
            omega[v, j] /= tot
            m += omega[v, j] * zo[v, j]
            s2 += omega[v, j] * omega[v, j]
        var = 0.0
        for j in range(Ne):
            var += omega[v, j] * (zo[v, j] - m) ** 2
        zm[v] = m
        den = 1 - s2
        zv[v] = var / den if (den != 0 and np.isfinite(var / den)) else 0.0
    return omega, zm, zv



@_nb.njit(cache=True, parallel=True)
def lpf_sparse_acc_nb(lw, r, cr, wo, eps):
    """Sparse LPF pass, accumulation step for one observation (opt-in fast_sparse): lw[r] -= term (term = log(cr * (Ne wo - 1) + 1 + eps), computed here), then each of
    those rows shifted so its minimum is 0. Rows split across numba threads. Same as the numpy lines to rounding."""
    Ne = lw.shape[1]
    for a in _nb.prange(r.shape[0]):
        v = r[a]
        mn = np.inf
        for j in range(Ne):
            lw[v, j] -= np.log(cr[a] * (Ne * wo[j] - 1) + 1 + eps)
            if lw[v, j] < mn:
                mn = lw[v, j]
        for j in range(Ne):
            lw[v, j] -= mn


@_nb.njit(cache=True, parallel=True)
def lpf_sparse_obs_nb(lw, r, cr, wo, eps, beta, zo):
    """Sparse LPF pass, update step for one observation (opt-in fast_sparse): lpf_sparse_acc_nb on rows r, then the
    tempered normalized weights om (len(r), Ne), weighted means zm and bias-corrected weighted variances zv (0 where
    undefined) of zo[r]. Rows split across numba threads. Same as the numpy lines of _lpf_sparse_pass to rounding."""
    Ne = lw.shape[1]
    nr = r.shape[0]
    om = np.empty((nr, Ne)); zm = np.empty(nr); zv = np.empty(nr)
    for a in _nb.prange(nr):
        v = r[a]
        mn = np.inf
        for j in range(Ne):
            lw[v, j] -= np.log(cr[a] * (Ne * wo[j] - 1) + 1 + eps)
            if lw[v, j] < mn:
                mn = lw[v, j]
        tot = 0.0
        for j in range(Ne):
            lw[v, j] -= mn
            om[a, j] = np.exp(-lw[v, j] * beta[v])
            tot += om[a, j]
        m = 0.0; s2 = 0.0
        for j in range(Ne):
            om[a, j] /= tot
            m += om[a, j] * zo[v, j]
            s2 += om[a, j] * om[a, j]
        var = 0.0
        for j in range(Ne):
            var += om[a, j] * (zo[v, j] - m) ** 2
        zm[a] = m
        den = 1 - s2
        zv[a] = var / den if (den != 0 and np.isfinite(var / den)) else 0.0
    return om, zm, zv


@_nb.njit(cache=True)
def _sys_draw_nb(w, u0):
    """systematic_sampling, deterministic part before the permutation: draws, the slots kept, the extra copies."""
    Ne = w.shape[0]
    cw = np.cumsum(w)
    cw[-1] = 1.01
    u = (u0 + np.arange(Ne)) / Ne
    draw = np.searchsorted(cw, u, side='right')
    seen = np.zeros(Ne, dtype=np.bool_)
    first = np.zeros(Ne, dtype=np.bool_)
    for k in range(Ne):
        if not seen[draw[k]]:
            seen[draw[k]] = True
            first[k] = True
    ind = np.zeros(Ne, dtype=np.int64)
    n_extra = 0
    for k in range(Ne):
        if seen[k]:
            ind[k] = k
        if not first[k]:
            n_extra += 1
    extra = np.empty(n_extra, dtype=np.int64)
    e = 0
    for k in range(Ne):
        if not first[k]:
            extra[e] = draw[k]; e += 1
    return ind, seen, extra


@_nb.njit(cache=True)
def _sys_fill_nb(ind, seen, extra, perm):
    e = 0
    for k in range(ind.shape[0]):
        if not seen[k]:
            ind[k] = extra[perm[e]]; e += 1
    return ind


def systematic_sampling_nb(w, rng):
    """systematic_sampling with the loops in numba; the same random draws (rng.random, then rng.permutation of the
    extra copies) and integer arithmetic, so the same indices."""
    ind, seen, extra = _sys_draw_nb(np.ascontiguousarray(w, dtype=np.float64), rng.random())
    return _sys_fill_nb(ind, seen, extra, rng.permutation(len(extra)))

def lpf_kernels():
    """(weights, CF merge) numba kernels for the LPF update: the prange versions when numba runs with more than
    one thread (NUMBA_NUM_THREADS / numba.set_num_threads), else the serial ones. Both give the same result."""
    if _nb.get_num_threads() > 1:
        return lpf_obs_weights_nbp, pf_merge_cf_nbp
    return lpf_obs_weights_nb, pf_merge_cf_nb


# ---------------------------------------------------------------------------
# Fused LPF pass (lpf_update(..., fused=True)): the whole serial observation loop of one tempering pass in one
# numba function, rows split across numba threads inside each observation. Same arithmetic, in the same order, as
# the use_numba=True path (dense: lpf_obs_weights_nb + pf_merge_cf_nb; sparse: the numpy weight lines of
# _lpf_sparse_pass, whose sums are numpy's pairwise sums, reproduced by _pw_sum, + pf_merge_cf_rows_nbp), and the
# same random draws (rng.random, rng.permutation through numba's Generator support, which advances the caller's
# generator), so the result matches that path at any thread count: bit-identical where the compiler emits the same
# floating-point operations for both (e.g. Apple M1), otherwise equal to rounding (~1e-9 relative per update on x86;
# cycled runs then drift apart chaotically, and can diverge if a rounding difference flips a resampling decision).
# ---------------------------------------------------------------------------

@_nb.njit(cache=True)
def _pw_term(a, b, m, k, mode):
    if mode == 0:
        return a[k]
    if mode == 1:
        return a[k] * b[k]
    if mode == 2:
        return a[k] * a[k]
    d = b[k] - m
    return a[k] * (d * d)


@_nb.njit(cache=True)
def _pw_leaf(a, b, m, s, n, mode):
    """numpy's pairwise_sum_DOUBLE for n <= 128 terms (k = s..s+n-1): sequential below 8 terms, else 8
    accumulators combined as ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)), then the remainder."""
    if n < 8:
        res = 0.0
        for i in range(n):
            res += _pw_term(a, b, m, s + i, mode)
        return res
    r0 = _pw_term(a, b, m, s, mode); r1 = _pw_term(a, b, m, s + 1, mode)
    r2 = _pw_term(a, b, m, s + 2, mode); r3 = _pw_term(a, b, m, s + 3, mode)
    r4 = _pw_term(a, b, m, s + 4, mode); r5 = _pw_term(a, b, m, s + 5, mode)
    r6 = _pw_term(a, b, m, s + 6, mode); r7 = _pw_term(a, b, m, s + 7, mode)
    top = n - n % 8
    i = 8
    while i < top:
        r0 += _pw_term(a, b, m, s + i, mode); r1 += _pw_term(a, b, m, s + i + 1, mode)
        r2 += _pw_term(a, b, m, s + i + 2, mode); r3 += _pw_term(a, b, m, s + i + 3, mode)
        r4 += _pw_term(a, b, m, s + i + 4, mode); r5 += _pw_term(a, b, m, s + i + 5, mode)
        r6 += _pw_term(a, b, m, s + i + 6, mode); r7 += _pw_term(a, b, m, s + i + 7, mode)
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += _pw_term(a, b, m, s + i, mode)
        i += 1
    return res


# numpy halves blocks above 128 terms (n2 = n//2 rounded down to a multiple of 8) recursively. Recursive numba
# functions cannot be called inside prange (unresolved symbol / crash), so the recursion is unrolled to 6 levels:
# up to PW_MAX_N terms (an ensemble size limit for the fused pass).
PW_MAX_N = 7000


@_nb.njit(cache=True)
def _pw1(a, b, m, s, n, mode):
    if n <= 128:
        return _pw_leaf(a, b, m, s, n, mode)
    n2 = n // 2; n2 -= n2 % 8
    return _pw_leaf(a, b, m, s, n2, mode) + _pw_leaf(a, b, m, s + n2, n - n2, mode)


@_nb.njit(cache=True)
def _pw2(a, b, m, s, n, mode):
    if n <= 128:
        return _pw_leaf(a, b, m, s, n, mode)
    n2 = n // 2; n2 -= n2 % 8
    return _pw1(a, b, m, s, n2, mode) + _pw1(a, b, m, s + n2, n - n2, mode)


@_nb.njit(cache=True)
def _pw3(a, b, m, s, n, mode):
    if n <= 128:
        return _pw_leaf(a, b, m, s, n, mode)
    n2 = n // 2; n2 -= n2 % 8
    return _pw2(a, b, m, s, n2, mode) + _pw2(a, b, m, s + n2, n - n2, mode)


@_nb.njit(cache=True)
def _pw4(a, b, m, s, n, mode):
    if n <= 128:
        return _pw_leaf(a, b, m, s, n, mode)
    n2 = n // 2; n2 -= n2 % 8
    return _pw3(a, b, m, s, n2, mode) + _pw3(a, b, m, s + n2, n - n2, mode)


@_nb.njit(cache=True)
def _pw5(a, b, m, s, n, mode):
    if n <= 128:
        return _pw_leaf(a, b, m, s, n, mode)
    n2 = n // 2; n2 -= n2 % 8
    return _pw4(a, b, m, s, n2, mode) + _pw4(a, b, m, s + n2, n - n2, mode)


@_nb.njit(cache=True)
def _pw_sum(a, b, m, s, n, mode):
    """numpy's pairwise summation (pairwise_sum_DOUBLE) of the terms a[k] (mode 0), a[k]*b[k] (1), a[k]**2 (2) or
    a[k]*(b[k]-m)**2 (3), k = s..s+n-1, n <= PW_MAX_N. Same order of operations as np.sum of the formed array
    (contiguous, one row), hence the same result."""
    if n <= 128:
        return _pw_leaf(a, b, m, s, n, mode)
    n2 = n // 2; n2 -= n2 % 8
    return _pw5(a, b, m, s, n2, mode) + _pw5(a, b, m, s + n2, n - n2, mode)


@_nb.njit(cache=True)
def np_sum_nb(a, b, m, mode):
    """np.sum of the terms of _pw_sum over a 1-D array (numpy adds the result to the identity 0.0)."""
    return 0.0 + _pw_sum(a, b, m, 0, a.shape[0], mode)


@_nb.njit(cache=True)
def _fused_weights_row(lw, omega, zm, zv, zo, v, c, A_i, eps, beta_v, numpy_sums):
    """Row v for one observation: lw[v] -= log(c*A_i + 1 + eps) (A_i = Ne*wo_i - 1), shifted to minimum 0; tempered
    normalized weights omega[v] = exp(-lw[v]*beta_v); weighted mean zm[v] and bias-corrected variance zv[v] (0 where
    undefined) of zo[v]. numpy_sums False: lpf_obs_weights_nb arithmetic (sequential sums, dense use_numba path);
    True: the numpy lines of _lpf_sparse_pass (pairwise sums)."""
    Ne = lw.shape[1]
    mn = np.inf
    for j in range(Ne):
        lw[v, j] -= np.log(c * A_i[j] + 1 + eps)
        if lw[v, j] < mn:
            mn = lw[v, j]
    if not numpy_sums:
        tot = 0.0
        for j in range(Ne):
            lw[v, j] -= mn
            omega[v, j] = np.exp(-lw[v, j] * beta_v)
            tot += omega[v, j]
        m = 0.0; s2 = 0.0
        for j in range(Ne):
            omega[v, j] /= tot
            m += omega[v, j] * zo[v, j]
            s2 += omega[v, j] * omega[v, j]
        var = 0.0
        for j in range(Ne):
            var += omega[v, j] * (zo[v, j] - m) ** 2
        zm[v] = m
        den = 1 - s2
        zv[v] = var / den if (den != 0 and np.isfinite(var / den)) else 0.0
        return
    for j in range(Ne):
        lw[v, j] -= mn
        omega[v, j] = np.exp(-lw[v, j] * beta_v)
    om = omega[v]
    zr = zo[v]
    tot = np_sum_nb(om, om, 0.0, 0)
    for j in range(Ne):
        om[j] = om[j] / tot
    m = np_sum_nb(om, zr, 0.0, 1)
    var = np_sum_nb(om, zr, m, 3) / (1 - np_sum_nb(om, om, 0.0, 2))
    zm[v] = m
    zv[v] = var if np.isfinite(var) else 0.0


@_nb.njit(cache=True)
def _fused_merge_row(zt, zo, rv, ind, L, m, va, wr, nmom, abs_floors):
    """Cornish-Fisher merge of row rv in place (x = zt[rv], xs = zo[rv, ind], xo = zo[rv], weights wr): the per-row
    arithmetic of pf_merge_cf_nb / pf_merge_cf_rows_nbp."""
    Ne = zt.shape[1]
    xa = np.empty(Ne); z = np.empty(Ne); zn = np.empty(Ne); dxt = np.empty(Ne)
    for j in range(Ne):
        xa[j] = L * (zo[rv, ind[j]] - m) + (1 - L) * (zt[rv, j] - m)
    mu_p = 0.0
    for j in range(Ne):
        mu_p += xa[j]
    mu_p /= Ne
    ss = 0.0
    for j in range(Ne):
        xa[j] -= mu_p
        ss += xa[j] * xa[j]
    sig_p = np.sqrt(ss / (Ne - 1))
    if abs_floors:
        tol_p = 1e-12
        sig_p = max(sig_p, 1e-12)
        sig_t = np.sqrt(max(va, 1e-12))
        gate = 1e-5
    else:   # relative to the variable's scale (as pf_merge_cf)
        tol_p = 1e-12 * max(max(abs(m), np.sqrt(max(va, 0.0))), _TINY)
        sig_t = np.sqrt(max(va, 0.0))
        gate = 1e-5 * sig_p
    for j in range(Ne):
        z[j] = xa[j] / sig_p if sig_p > tol_p else 0.0
    if nmom >= 3:
        s2 = 0.0; s3 = 0.0; m3t = 0.0; maxz = 0.0; sk = 0.0
        for j in range(Ne):
            dxt[j] = zo[rv, j] - m
            w2 = wr[j] * wr[j]
            s2 += w2; s3 += w2 * wr[j]
            m3t += wr[j] * dxt[j] * dxt[j] * dxt[j]
            az = abs(z[j])
            if az > maxz:
                maxz = az
            sk += z[j] * z[j] * z[j]
        if maxz < 1e-6:
            maxz = 1.0
        denom3 = 1 - 3 * s2 + 2 * s3
        if (sig_t > gate) and (denom3 > 1e-4):
            skew_t = (m3t / denom3) / sig_t**3
        else:
            skew_t = 0.0
        skew_p = sk * Ne / ((Ne - 1) * (Ne - 2))
        neff = 1.0 / s2
        dS = skew_t - skew_p
        dS = dS * dS**2 / (dS**2 + 6.0 / neff + 6.0 / Ne)
        lim = 2.85 / maxz
        dS = min(max(dS, -lim), lim)
        for j in range(Ne):
            zn[j] = z[j] + (dS / 6) * (z[j] * z[j] - 1)
        if nmom >= 4:
            kp = _wkurt_row(xa, xa, False)
            kt = _wkurt_row(dxt, wr, True)
            if not (np.isfinite(kt) and np.isfinite(kp) and sig_t > gate):
                kt = 0.0; kp = 0.0
            dK = kt - kp
            dK = dK * dK**2 / (dK**2 + 24.0 / neff + 24.0 / Ne)
            lim = 4.0 / (maxz * maxz)
            dK = min(max(dK, -lim), lim)
            for j in range(Ne):
                z3 = z[j] * z[j] * z[j]
                zn[j] += (dK / 24) * (z3 - 3 * z[j]) - (dS * dS / 36) * (2 * z3 - 5 * z[j])
        mz = 0.0
        for j in range(Ne):
            mz += zn[j]
        mz /= Ne
        sz = 0.0
        for j in range(Ne):
            zn[j] -= mz
            sz += zn[j] * zn[j]
        sz = np.sqrt(sz / (Ne - 1))
        for j in range(Ne):
            z[j] = zn[j] / sz if sz > 1e-12 else 0.0
    for j in range(Ne):
        val = m + sig_t * z[j]
        if (not np.isfinite(val)) or sig_p <= tol_p:
            val = zo[rv, ind[j]]
        zt[rv, j] = val


@_nb.njit(cache=True, parallel=True)
def lpf_fused_reg(C, A, eps, sparse, cptr, cobs):
    """Localized negative log-weights of all observations for the regularization step (lw, Nv x Ne): for each row v
    and each observation i in order (dense: all; sparse: those with v among their rows, cptr/cobs = CSC lists),
    lw[v] -= log(C[i, v]*A[i] + 1 + eps), then shifted to minimum 0. Rows split across numba threads; the per-row
    arithmetic is that of the Python loop, so the result is the same bit for bit."""
    Ny, Nv = C.shape
    Ne = A.shape[1]
    lw = np.zeros((Nv, Ne))
    for v in _nb.prange(Nv):
        nobs = (cptr[v + 1] - cptr[v]) if sparse else Ny
        for t in range(nobs):
            i = cobs[cptr[v] + t] if sparse else t
            c = C[i, v]
            mn = np.inf
            for j in range(Ne):
                lw[v, j] -= np.log(c * A[i, j] + 1 + eps)
                if lw[v, j] < mn:
                    mn = lw[v, j]
            for j in range(Ne):
                lw[v, j] -= mn
    return lw


@_nb.njit(cache=True, parallel=True)
def lpf_fused_pass(z, zo, C, A, eps, beta, iy1, nx, skip, sparse, rptr, ridx, resample_neff, nmom, abs_floors, rng,
                   lw, omega, zm, zv, last_acc, last_merge):
    """One LPF update pass over all observations (CF merge), in place on z (rows of zo = z at the start of the pass).

    Observations with skip[i] (skip_uninformative: exactly uniform likelihood weights) are left out entirely (no
    weight accumulation, resampling or merge). For each other observation i: row iy1[i] is updated first (weights), the resampling test is made on its tempered
    weights (skip if beta = 0, exactly uniform weights, or not 1 < resample_neff*Ne*sum(w^2)), indices are drawn by
    systematic resampling from rng (rng.random, rng.permutation, as systematic_sampling), then every row (dense) or
    the rows ridx[rptr[i]:rptr[i+1]] (sparse) gets its weights updated and, if resampled, is merged with loc =
    C[i, v]*beta[v] (prange). lw, omega, zm, zv (Nv x Ne, Nv) are work arrays; after the call omega holds the weights
    after the last observation (rows touched by it). Sparse: last_acc/last_merge (Nv) get the index of the last
    observation that touched/merged each row.

    Returns (status, uniq, last_any): status 1 if a weighted mean is NaN (dense: state rows < nx; sparse: the
    observation's rows), else 0; uniq (Ny) distinct particles drawn per observation (NaN where skipped); last_any the
    last observation merged (-1 if none)."""
    Ny = C.shape[0]
    Nv, Ne = zo.shape
    uniq = np.full(Ny, np.nan)
    last_any = -1
    ind = np.zeros(Ne, dtype=np.int64)
    for i in range(Ny):
        if skip[i]:
            continue
        k = iy1[i]
        A_i = A[i]
        s0 = rptr[i] if sparse else 0
        nr = (rptr[i + 1] - s0) if sparse else Nv
        _fused_weights_row(lw, omega, zm, zv, zo, k, C[i, k], A_i, eps, beta[k], sparse)
        wk = omega[k]
        wmax = -np.inf; wmin = np.inf
        for j in range(Ne):
            if wk[j] > wmax:
                wmax = wk[j]
            if wk[j] < wmin:
                wmin = wk[j]
        do = (beta[k] > 0) and (wmax != wmin) and (1 < resample_neff * Ne * np_sum_nb(wk, wk, 0.0, 2))
        if do:
            ind0, seen, extra = _sys_draw_nb(wk, rng.random())
            ind = _sys_fill_nb(ind0, seen, extra, rng.permutation(extra.shape[0]))
            nu = 0
            for j in range(Ne):
                if seen[j]:
                    nu += 1
            uniq[i] = nu
        for a in _nb.prange(nr):
            v = np.int64(ridx[s0 + a]) if sparse else np.int64(a)
            if v != k:
                _fused_weights_row(lw, omega, zm, zv, zo, v, C[i, v], A_i, eps, beta[v], sparse)
            if sparse:
                last_acc[v] = i
                if do:
                    last_merge[v] = i
            if do:
                _fused_merge_row(z, zo, v, ind, C[i, v] * beta[v], zm[v], zv[v], omega[v], nmom, abs_floors)
        if do:
            last_any = i
        if sparse:
            for a in range(nr):
                if np.isnan(zm[ridx[s0 + a]]):
                    return 1, uniq, last_any
        else:
            for v in range(nx):
                if np.isnan(zm[v]):
                    return 1, uniq, last_any
    return 0, uniq, last_any


# ---------------------------------------------------------------------------
# Serial EnSRF (Whitaker & Hamill 2002) kernels: EnSRF_update(..., use_numba=True / fused=True / sparse=True).
# Per observation i (hxo = obs-space perturbations of ob i, d = y_i - mean h_i(x)):
#   var_den = hxo.hxo/(Ne-1) + var_y, beta = 1/(1 + sqrt(var_y/var_den)),
#   for every row v (state rows with rho = C[i, v]; obs-space rows with rho = HCH[i, v]):
#   K = (xp[v].hxo/(Ne-1))*rho/var_den, xm[v] += K*d, xp[v] -= beta*(K*hxo),
# the same arithmetic, in the same order, as the numpy lines of EnSRF_update except the dot products, which are
# sequential sums over members here (BLAS in numpy), so the two agree to rounding. Rows are split across numba
# threads (prange); every row's arithmetic is fixed, so results do not depend on the number of threads. The
# self-variance hxo.hxo is a reduction over members in fixed blocks of ENSRF_BS terms (parallel over blocks, blocks
# combined in order): deterministic at any thread count, and one sequential block for Ne <= ENSRF_BS. With sparse, only
# the rows listed for the observation (CSR: idx[ptr[i]:ptr[i+1]]) are visited; rows with rho = 0 get K = 0 and are
# unchanged in the dense loop too, so sparse and dense give the same numbers.
# ---------------------------------------------------------------------------
ENSRF_BS = 64


@_nb.njit(cache=True)
def _ensrf_row(m, p, v, hxo, rho, d, var_den, beta, nm1):
    Ne = hxo.shape[0]
    s = 0.0
    for j in range(Ne):
        s += p[v, j] * hxo[j]
    P = s / nm1
    P = P * rho
    K = P / var_den
    m[v] = m[v] + K * d
    for j in range(Ne):
        p[v, j] = p[v, j] - beta * (K * hxo[j])


@_nb.njit(cache=True, parallel=True)
def _ensrf_one_ob(xm, xp, hxm, hxp, i, yi, crow, hrow, var_y, sparse, sptr, sidx, optr, oidx, hxo, part):
    '''Update of the state (xm, xp) and obs-space (hxm, hxp) means/perturbations by observation i, in place.'''
    Nx, Ne = xp.shape
    Ny = hxp.shape[0]
    nm1 = Ne - 1.0
    for j in range(Ne):
        hxo[j] = hxp[i, j]
    d = yi - hxm[i]
    nb = (Ne + ENSRF_BS - 1) // ENSRF_BS
    if nb == 1:
        ss = 0.0
        for j in range(Ne):
            ss += hxo[j] * hxo[j]
    else:
        for b in _nb.prange(nb):
            s = 0.0
            for j in range(b * ENSRF_BS, min(Ne, (b + 1) * ENSRF_BS)):
                s += hxo[j] * hxo[j]
            part[b] = s
        ss = 0.0
        for b in range(nb):
            ss += part[b]
    var_den = ss / nm1 + var_y
    beta = 1 / (1 + np.sqrt(var_y / var_den))
    nx = (sptr[i + 1] - sptr[i]) if sparse else Nx
    for a in _nb.prange(nx):
        v = np.int64(sidx[sptr[i] + a]) if sparse else np.int64(a)
        _ensrf_row(xm, xp, v, hxo, crow[v], d, var_den, beta, nm1)
    ny = (optr[i + 1] - optr[i]) if sparse else Ny
    for a in _nb.prange(ny):
        v = np.int64(oidx[optr[i] + a]) if sparse else np.int64(a)
        _ensrf_row(hxm, hxp, v, hxo, hrow[v], d, var_den, beta, nm1)


def ensrf_ob_nb(xm, xp, hxm, hxp, i, yi, C, HCH, var_y, sparse, sptr, sidx, optr, oidx, hxo, part):
    '''One observation of the serial EnSRF in numba (use_numba=True, fused=False); see ensrf_fused.'''
    _ensrf_one_ob(xm, xp, hxm, hxp, i, yi, C[i], HCH[i], var_y, sparse, sptr, sidx, optr, oidx, hxo, part)


@_nb.njit(cache=True, parallel=True)
def ensrf_fused(xm, xp, hxm, hxp, y, C, HCH, var_y, skip, sparse, sptr, sidx, optr, oidx):
    '''Whole serial EnSRF observation loop in one numba function (EnSRF_update(..., fused=True)), in place on xm, xp
    (Nx, Nx x Ne) and hxm, hxp (Ny, Ny x Ne). Observations with skip[i] are not assimilated. Same arithmetic as
    _ensrf_one_ob (the use_numba=True path), so bit-identical to it at any number of numba threads.'''
    Nx, Ne = xp.shape
    Ny = hxp.shape[0]
    nm1 = Ne - 1.0
    hxo = np.empty(Ne)
    nb = (Ne + ENSRF_BS - 1) // ENSRF_BS
    part = np.zeros(nb)
    for i in range(Ny):
        if skip[i]:
            continue
        for j in range(Ne):
            hxo[j] = hxp[i, j]
        d = y[i] - hxm[i]
        if nb == 1:
            ss = 0.0
            for j in range(Ne):
                ss += hxo[j] * hxo[j]
        else:
            for b in _nb.prange(nb):
                s = 0.0
                for j in range(b * ENSRF_BS, min(Ne, (b + 1) * ENSRF_BS)):
                    s += hxo[j] * hxo[j]
                part[b] = s
            ss = 0.0
            for b in range(nb):
                ss += part[b]
        var_den = ss / nm1 + var_y
        beta = 1 / (1 + np.sqrt(var_y / var_den))
        nx = (sptr[i + 1] - sptr[i]) if sparse else Nx
        for a in _nb.prange(nx):
            v = np.int64(sidx[sptr[i] + a]) if sparse else np.int64(a)
            _ensrf_row(xm, xp, v, hxo, C[i, v], d, var_den, beta, nm1)
        ny = (optr[i + 1] - optr[i]) if sparse else Ny
        for a in _nb.prange(ny):
            v = np.int64(oidx[optr[i] + a]) if sparse else np.int64(a)
            _ensrf_row(hxm, hxp, v, hxo, HCH[i, v], d, var_den, beta, nm1)


def ensrf_rows(C, HCH):
    '''CSR row lists of the EnSRF sparse update: for each observation i, the state rows with C[i] > 0 and the
    obs-space rows with HCH[i] > 0 plus i itself (increasing order). Returns (sptr, sidx, optr, oidx), int64.'''
    Ny = C.shape[0]
    ii, vv = np.nonzero(C > 0)
    sptr = np.zeros(Ny + 1, dtype=np.int64)
    np.cumsum(np.bincount(ii, minlength=Ny), out=sptr[1:])
    M = HCH > 0
    M[np.arange(Ny), np.arange(Ny)] = True
    oi, ov = np.nonzero(M)
    optr = np.zeros(Ny + 1, dtype=np.int64)
    np.cumsum(np.bincount(oi, minlength=Ny), out=optr[1:])
    return sptr, vv.astype(np.int64), optr, ov.astype(np.int64)
