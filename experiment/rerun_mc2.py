import numpy as np

rng = np.random.default_rng(42)
EPS0 = 8.8541878128e-12
MU0 = 4e-7*np.pi
N = 300000

freqs = np.array([1e5, 1e6, 1e7, 1e8])
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

eps_s0, eps_inf0, tau0, sdc0 = 6.3127, 5.7643, 2.0380e-7, 2.0775e-6
u_eps_s_rel, u_eps_inf_rel, u_tau_rel, u_sdc_rel = 0.05, 0.05, 0.20, 0.25

D0, d0 = 0.050, 0.010
u_D, u_d = 0.00005, 0.00003

def uC(C): return np.sqrt((0.01*C)**2 + (0.01e-12)**2)
U_PHI = 0.02*np.pi/180
def uG(omega_C): return omega_C*U_PHI

u_cal = 0.01

u_remount_C = np.array([0.0309, 0.0145, 0.0104, 0.0102])
u_remount_G = np.array([0.1811, 0.2098, 0.1783, 0.1159])

g0, u_g = 20e-6, 10e-6

SOURCES = ['material', 'G_inst', 'C_inst', 'remount', 'airgap', 'cal', 'thickness', 'diameter']

def sample_material(n, on):
    if on:
        eps_s = rng.normal(eps_s0, eps_s0*u_eps_s_rel, n)
        eps_inf = rng.normal(eps_inf0, eps_inf0*u_eps_inf_rel, n)
        tau = rng.lognormal(np.log(tau0), u_tau_rel, n)
        sdc = np.abs(rng.normal(sdc0, sdc0*u_sdc_rel, n))
    else:
        eps_s = np.full(n, eps_s0); eps_inf = np.full(n, eps_inf0)
        tau = np.full(n, tau0); sdc = np.full(n, sdc0)
    return eps_s, eps_inf, tau, sdc

def complex_eps(eps_s, eps_inf, tau, sdc, f):
    w = 2*np.pi*f
    return eps_inf + (eps_s-eps_inf)/(1+1j*w*tau) - 1j*sdc/(w*EPS0)

def run_mc(n, freq_idx, enable):
    f = freqs[freq_idx]; w = 2*np.pi*f
    eps_s, eps_inf, tau, sdc = sample_material(n, enable.get('material', True))
    eps_true = complex_eps(eps_s, eps_inf, tau, sdc, f)

    D = rng.normal(D0, u_D, n) if enable.get('diameter', True) else np.full(n, D0)
    d = rng.normal(d0, u_d, n) if enable.get('thickness', True) else np.full(n, d0)
    A = np.pi*D**2/4

    g = np.clip(rng.normal(g0, u_g, n), 0, None) if enable.get('airgap', True) else np.full(n, g0)
    Y_eff = 1j*w*EPS0*A/(g + d/eps_true)
    G_eff, C_eff = Y_eff.real, Y_eff.imag/w

    C_meas = rng.normal(C_eff, uC(np.abs(C_eff))) if enable.get('C_inst', True) else C_eff.copy()
    G_meas = rng.normal(G_eff, uG(np.abs(C_eff)*w)) if enable.get('G_inst', True) else G_eff.copy()

    if enable.get('cal', True):
        C_meas = C_meas*(1+rng.normal(0, u_cal, n))
        G_meas = G_meas*(1+rng.normal(0, u_cal, n))

    if enable.get('remount', True):
        C_meas = C_meas*(1+rng.normal(0, u_remount_C[freq_idx], n))
        G_meas = G_meas*(1+rng.normal(0, u_remount_G[freq_idx], n))

    D_ext = rng.normal(D0, u_D, n) if enable.get('diameter', True) else np.full(n, D0)
    d_ext = rng.normal(d0, u_d, n) if enable.get('thickness', True) else np.full(n, d0)
    A_ext = np.pi*D_ext**2/4

    erp_hat = C_meas*d_ext/(EPS0*A_ext)
    erpp_hat = G_meas*d_ext/(w*EPS0*A_ext)
    eps_hat = erp_hat - 1j*erpp_hat

    gamma = 1j*w*np.sqrt(MU0*EPS0*eps_hat)
    gamma = np.where(gamma.real < 0, -gamma, gamma)
    return 8.685889638*gamma.real

print(f"{'source':24s}", *[f"{l:>10s}" for l in flabels])
table = {}
sums = {}
for fi, lbl in enumerate(flabels):
    full = {s: True for s in SOURCES}
    A_full = run_mc(N, fi, full)
    total_var = np.var(A_full)
    A0 = np.median(A_full)
    contribs = {}
    for s in SOURCES:
        only = {k: (k == s) for k in SOURCES}
        A_s = run_mc(N, fi, only)
        contribs[s] = np.var(A_s)
    total_indiv = sum(contribs.values())
    table[lbl] = {s: 100*contribs[s]/total_indiv for s in SOURCES}
    sums[lbl] = (A0, total_var, total_indiv)

for s in SOURCES:
    print(f"{s:24s}", *[f"{table[l][s]:10.2f}" for l in flabels])

print()
for lbl in flabels:
    A0, totvar, totindiv = sums[lbl]
    print(lbl, "median A=%.6f"%A0, "sum_of_shares=%.1f%%"%sum(table[lbl].values()), "approx_ratio=%.1f%%"%(100*totindiv/totvar))
