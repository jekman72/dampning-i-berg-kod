import numpy as np
import scipy.io as sio
from scipy.optimize import least_squares

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']
EPS0 = 8.8541878128e-12

f_ref = D.T6.gnejs.l[0].f

def regrid(item):
    f = np.atleast_1d(item.f); er = np.atleast_1d(item.er)
    if len(f) == 0: return None
    if len(f) != len(f_ref) or not np.allclose(f, f_ref):
        er = np.interp(f_ref, f, er.real) + 1j*np.interp(f_ref, f, er.imag)
    return er

def mounting_curves(field):
    mountings = []
    for series in ['T6', 'T7', 'T8', 'T9']:
        Dseries = getattr(D, series)
        if field not in Dseries._fieldnames: continue
        l = getattr(Dseries, field).l
        arr = np.atleast_1d(l)
        if arr.ndim <= 1:
            for item in arr.reshape(-1):
                v = regrid(item)
                if v is not None: mountings.append(v)
        else:
            nside, nrep = arr.shape
            if series == 'T7':
                for s in range(nside):
                    for r in range(nrep):
                        v = regrid(arr[s, r])
                        if v is not None: mountings.append(v)
            elif series == 'T8':
                for s in range(nside):
                    vs = [regrid(arr[s, r]) for r in range(nrep)]
                    vs = [v for v in vs if v is not None]
                    if vs: mountings.append(np.mean(vs, axis=0))
            elif series == 'T9':
                if field in ('gnejs', 'sangis'):
                    for s in range(nside):
                        v = regrid(arr[s, 0])
                        if v is not None: mountings.append(v)
                else:
                    for s in range(nside):
                        for r in range(nrep):
                            v = regrid(arr[s, r])
                            if v is not None: mountings.append(v)
    return np.array(mountings)

field = 'gnejs'
mounts = mounting_curves(field)
er_mean = np.mean(mounts, axis=0)

mask = (f_ref >= 1e5) & (f_ref <= 1e7)   # 100kHz-10MHz, trustworthy band
f_fit = f_ref[mask]
er_fit = er_mean[mask]
omega = 2*np.pi*f_fit

def model(params):
    eps_s, eps_inf, log_tau, sigma_dc = params
    tau = 10**log_tau
    eps = eps_inf + (eps_s-eps_inf)/(1+1j*omega*tau) - 1j*sigma_dc/(omega*EPS0)
    return eps

def resid(params):
    eps = model(params)
    r = eps - er_fit
    return np.concatenate([r.real, r.imag])

x0 = [6.5, 5.5, np.log10(2e-7), 1e-4]
res = least_squares(resid, x0, method='lm', max_nfev=20000)
eps_s, eps_inf, log_tau, sigma_dc = res.x
tau = 10**log_tau
print("Fitted gnejs Debye parameters (100kHz-10MHz fit):")
print(f"  eps_s = {eps_s:.4f}")
print(f"  eps_inf = {eps_inf:.4f}")
print(f"  tau = {tau:.4e} s  (fr = {1/(2*np.pi*tau)/1e6:.4f} MHz)")
print(f"  sigma_dc = {sigma_dc:.4e} S/m")

# covariance / parameter uncertainty estimate
J = res.jac
try:
    cov = np.linalg.inv(J.T @ J) * np.var(res.fun)
    perr = np.sqrt(np.diag(cov))
    print("Approx. 1-sigma fit uncertainty (absolute):", perr)
    print("Relative fit uncertainty (%):", 100*np.abs(perr/np.array([eps_s,eps_inf,tau,sigma_dc])))
except Exception as e:
    print("cov failed:", e)

# goodness of fit check
eps_model_full = model(res.x)
print("\nFit residual RMS (real):", np.std((eps_model_full-er_fit).real))
print("Fit residual RMS (imag):", np.std((eps_model_full-er_fit).imag))
print("Typical |er_fit|:", np.mean(np.abs(er_fit)))
