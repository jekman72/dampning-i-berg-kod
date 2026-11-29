import numpy as np

rng = np.random.default_rng(42)
EPS0 = 8.8541878128e-12
MU0 = 4.0e-7*np.pi

# Nominal parameters and relative std from table 2 (gneiss-fitted synthetic example)
eps_s0, eps_s_rel = 6.31, 0.05
eps_inf0, eps_inf_rel = 5.76, 0.05
tau0, tau_rel = 2.04e-7, 0.20
sdc0, sdc_rel = 2.1e-6, 0.25

def A_dBperm(eps_s, eps_inf, tau, sdc, f):
    w = 2*np.pi*f
    eps_debye = eps_inf + (eps_s-eps_inf)/(1+1j*w*tau)
    eps_eff = eps_debye - 1j*sdc/(w*EPS0)
    gamma = 1j*w*np.sqrt(MU0*EPS0*eps_eff)
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    return 8.685889638*np.real(gamma)

freqs = [1e5, 1e6, 1e7, 1e8]
N = 2_000_000

print(f"{'f':>8s}  {'MC std(A)':>12s}  {'Analytisk std(A)':>18s}  {'Avvikelse':>10s}")
for f in freqs:
    # Monte Carlo
    eps_s = rng.normal(eps_s0, eps_s0*eps_s_rel, N)
    eps_inf = rng.normal(eps_inf0, eps_inf0*eps_inf_rel, N)
    # lognormal with given mean and relative std (coefficient of variation cv)
    def lognorm_samples(mean, cv, n):
        sigma2 = np.log(1+cv**2)
        mu = np.log(mean) - sigma2/2
        return rng.lognormal(mu, np.sqrt(sigma2), n)
    tau = lognorm_samples(tau0, tau_rel, N)
    sdc = lognorm_samples(sdc0, sdc_rel, N)

    A = A_dBperm(eps_s, eps_inf, tau, sdc, f)
    mc_std = np.std(A)

    # Analytical first-order (delta method / linearized) error propagation
    # partial derivatives via central finite differences at nominal point
    def A_nom(**kw):
        p = dict(eps_s=eps_s0, eps_inf=eps_inf0, tau=tau0, sdc=sdc0, f=f)
        p.update(kw)
        return A_dBperm(p['eps_s'], p['eps_inf'], p['tau'], p['sdc'], p['f'])

    h = 1e-6
    params = {
        'eps_s': (eps_s0, eps_s0*eps_s_rel),
        'eps_inf': (eps_inf0, eps_inf0*eps_inf_rel),
        'tau': (tau0, tau0*tau_rel),
        'sdc': (sdc0, sdc0*sdc_rel),
    }
    var_total = 0.0
    for name, (nom, std) in params.items():
        step = nom*1e-5 if nom != 0 else 1e-5
        plus = A_nom(**{name: nom+step})
        minus = A_nom(**{name: nom-step})
        deriv = (plus-minus)/(2*step)
        var_total += (deriv*std)**2
    analytic_std = np.sqrt(var_total)

    dev = 100*(mc_std-analytic_std)/analytic_std
    print(f"{f:8.0e}  {mc_std:12.6f}  {analytic_std:18.6f}  {dev:9.2f}%")
