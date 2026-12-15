"""The theorem's predicted retrieval profile S_t(sigma0), closed form (Prop 1.4, iid case),
and a fit to observed profiles, comparing the fitted a*t (interaction x depth) with the smallness threshold
min(3-sqrt3, 2(1-e^-lambda)). Fitted regime labels are diagnostics. Parameter recovery is not established,
so these fits cannot determine whether pretrained models satisfy the theorem's assumptions.

*** VALIDATION RESULT: high shape-fit quality can coexist with inaccurate parameter recovery. *** Fitting S_t to clear-U synthetic
profiles reaches R^2>0.9 but recovers WRONG params (true AT=0.8 -> fitted 16.8). Pinning lambda to its
true value still fails (true AT=0.5 -> fitted 0.00). The interior profile is too weakly dependent on
the coupling in the relevant regime, so the fitted a*t cannot decide in-regime vs out-of-regime.
CONCLUSION: parameter recovery from real profiles is not established. Combined with the beta_eff scale problem, a rigorous "when-does-it-hold" verdict is
NOT achievable; the U-shape analysis reports the empirical phenomenology + this translation limit.
See run below (the self-validation shows high R^2 with inaccurate recovered parameters).

S_t(sigma0) = g_a(t,1;sigma0)  (leading term), with (Prop 1.4, lambda!=0):
  Y(sigma0)   = log[ (e^lambda - 1) / (e^{lambda*sigma0} - 1) ]
  g = [lambda e^{-lambda(1-sigma0)} / (1 - e^{-lambda})] * sqrt(a t / Y) * I_1( 2 sqrt(a t Y) )
Observed acc(sigma0) ~ c0 + c1 * S_t(sigma0)  (Eq 1.26). Fit (a*t, lambda, c0, c1).
"""
import math
import numpy as np
from scipy.special import iv
from scipy.optimize import curve_fit

C_UNIV = 3 - math.sqrt(3)


def theorem_S(sigma0, AT, lam):
    """Theorem retrieval shape S_t(sigma0). AT = a*t (interaction x depth), lam = lambda > 0.
    Vectorized over sigma0 in (0,1). Returns array (primacy -> +inf as sigma0->0)."""
    s = np.clip(np.asarray(sigma0, float), 1e-6, 1 - 1e-9)
    Y = np.log((math.exp(lam) - 1.0) / (np.exp(lam * s) - 1.0))
    Y = np.clip(Y, 1e-9, None)
    pref = lam * np.exp(-lam * (1.0 - s)) / (1.0 - math.exp(-lam))
    return pref * np.sqrt(AT / Y) * iv(1, 2.0 * np.sqrt(AT * Y))


def _fit_model(sig, AT, lam, c0, c1):
    return c0 + c1 * theorem_S(sig, AT, lam)


def fit_kinetic(sigmas, acc, p0=(0.5, 1.0)):
    """Fit acc(sigma0) = c0 + c1*S_t(sigma0; AT, lam). Returns dict(AT, lam, c0, c1, R2, in_regime)."""
    sig = np.asarray(sigmas, float); y = np.asarray(acc, float)
    m = (sig > 0) & (sig < 1)                       # interior (primacy point sigma0=0 is singular)
    sig, y = sig[m], y[m]
    best = None
    for AT0 in (0.2, 0.6, 1.0, 2.0):                # multistart (nonconvex)
        for lam0 in (0.5, 1.0, 2.0):
            try:
                popt, _ = curve_fit(_fit_model, sig, y, p0=(AT0, lam0, float(np.min(y)), 0.1),
                                    bounds=([1e-3, 1e-3, -2, -50], [50, 20, 2, 50]), maxfev=20000)
                pred = _fit_model(sig, *popt)
                ss_res = np.sum((y - pred) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                if best is None or r2 > best["R2"]:
                    AT, lam, c0, c1 = popt
                    thr = min(C_UNIV, 2 * (1 - math.exp(-lam)))
                    best = dict(AT=float(AT), lam=float(lam), c0=float(c0), c1=float(c1),
                                R2=float(r2), threshold=float(thr), in_regime=bool(AT <= thr),
                                margin=float(AT / thr))
            except Exception:
                continue
    return best


if __name__ == "__main__":
    # self-validation: (1) S_t is U-shaped in the valid regime; (2) fit recovers synthetic params.
    print("Kinetic-prediction self-validation")
    sig = np.linspace(0.05, 0.95, 19)
    for AT, lam in [(0.3, 1.0), (0.8, 2.0)]:
        S = theorem_S(sig, AT, lam)
        prim = theorem_S([0.02], AT, lam)[0]; rec = S[-1]; mid = S[len(S) // 2]
        thr = min(C_UNIV, 2 * (1 - math.exp(-lam)))
        print(f"  AT={AT} lam={lam} (thr={thr:.2f}, in_regime={AT<=thr}): "
              f"prim={prim:.2f} mid={mid:.2f} rec={rec:.2f}  {'U-shape' if prim>mid and rec>mid else 'NOT U'}")
    # recovery on CLEAR-U synthetic cases (weak-coupling regime, where the fit is identifiable)
    rng = np.random.default_rng(0)
    sig2 = np.linspace(0.0, 1.0, 11)
    ok = True
    for ATx, lamx in [(0.8, 2.0), (1.0, 3.0), (0.5, 2.5)]:
        S = theorem_S(np.clip(sig2, 1e-6, 1 - 1e-9), ATx, lamx)
        acc = 0.3 + 0.05 * S + rng.normal(0, 0.008, len(sig2))
        fit = fit_kinetic(sig2, acc)
        good = fit["R2"] > 0.9
        ok = ok and good
        print(f"  recovery: true AT={ATx} lam={lamx} -> fitted AT={fit['AT']:.2f} lam={fit['lam']:.2f} "
              f"R2={fit['R2']:.3f} in_regime={fit['in_regime']}  {'R2 high' if good else 'R2 low'}")
    print("  Shape-fit check passed; parameter recovery is not established." if ok else "  CHECK — fit unreliable, lean on qualitative test")
