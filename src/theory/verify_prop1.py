import numpy as np
rng = np.random.default_rng(0)
D = 1024; d = 7
g = rng.uniform(0.5, 1.5, D)          # per-dim gain, nonzero
c = rng.normal(0, 1.0, D); c[d] = 0.0 # content, c_d = 0
S = np.sqrt(np.sum(np.delete(c, d)**2))
cbar = c.mean()

def rmsnorm(h): return g * h / np.sqrt(np.mean(h**2))
def lnorm(h):
    mu = h.mean(); sig = np.sqrt(np.mean((h-mu)**2))
    return g * (h - mu) / sig

mask = np.ones(D, bool); mask[d] = False
y0_rms = rmsnorm(c); y0_ln = lnorm(c)
sig_c = np.sqrt(np.mean((c-c.mean())**2))

for M in [0.0, 10., 100., 1000., 1e5]:
    h = c.copy(); h[d] = M
    yr = rmsnorm(h); yl = lnorm(h)
    lam = S / np.sqrt(M**2 + S**2)
    # (1) RMS: y_{-d}(c,M) = lam * y_{-d}(c,0)  -- exact
    err1 = np.max(np.abs(yr[mask] - lam * y0_rms[mask]))
    # (3) sigma_M closed form
    sigM = np.sqrt((M**2 + S**2)/D - (cbar + M/D)**2)
    mu = h.mean(); sig_emp = np.sqrt(np.mean((h-mu)**2))
    err3 = abs(sigM - sig_emp)
    # (2) LN decomposition: y_{-d} = (sig_c/sig_M) y0_ln_{-d} - (M/(D sig_M)) g_{-d}
    pred = (sig_c/sigM) * y0_ln[mask] - (M/(D*sigM)) * g[mask]
    err2 = np.max(np.abs(yl[mask] - pred))
    # (4) probe T = sum_{j!=d} y_j/g_j
    T_ln = np.sum(yl[mask]/g[mask]);  T_ln_pred = (cbar - M*(D-1)/D)/sigM
    T_rms = np.sum(yr[mask]/g[mask]); T_rms_pred = D*cbar*np.sqrt(D)/np.sqrt(M**2+S**2)
    # (5) saturation
    yd_rms = yr[d]; yd_ln = yl[d]
    print(f"M={M:9.1f} err_rms_scal={err1:.2e} err_sig={err3:.2e} err_ln_decomp={err2:.2e} "
          f"T_ln={T_ln:8.3f}(pred {T_ln_pred:8.3f}) T_rms={T_rms:8.3f}(pred {T_rms_pred:8.3f}) "
          f"yd_rms={yd_rms:7.3f} yd_ln={yd_ln:7.3f}")
print("limits: g_d*sqrt(D)=", g[d]*np.sqrt(D), " g_d*sqrt(D-1)=", g[d]*np.sqrt(D-1), " -sqrt(D-1)=", -np.sqrt(D-1))
# direction invariance check under RMS
h = c.copy(); h[d] = 500.
u = rmsnorm(h)[mask]; v = y0_rms[mask]
print("RMS cos(y_-d(M), y_-d(0)) =", u@v/np.linalg.norm(u)/np.linalg.norm(v))
# multiple outliers, mixed signs, LN common-mode cancellation
O = [7, 21, 90]; h2 = c.copy(); h2[O] = [800., -790., 30.]
mask2 = np.ones(D, bool); mask2[O] = False
c2 = c.copy(); c2[O] = 0.0
lam2 = np.sqrt(np.sum(c2[mask2]**2)/(np.sum(np.array([800.,-790.,30.])**2)+np.sum(c2[mask2]**2)))
print("multi-outlier RMS scaling err:", np.max(np.abs(rmsnorm(h2)[mask2] - lam2*rmsnorm(c2)[mask2])))
print("multi-outlier LN sum M_d =", 800-790+30, " -> common mode coeff (sumM/D)/sigma:",
      (40/D)/np.sqrt(np.mean((h2-h2.mean())**2)))
