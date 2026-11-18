import numpy as np

rng = np.random.default_rng(42)
EPS0 = 8.8541878128e-12
MU0 = 4e-7*np.pi
N = 200000

freqs = np.array([1e5, 1e6, 1e7, 1e8])
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

# --- Material: gnejs-fitted Debye (replacing the old assumed 7.0/5.5/2e-7/1e-4) ---
eps_s0, eps_inf0, tau0, sdc0 = 6.3127, 5.7643, 2.0380e-7, 2.0775e-6
u_eps_s_rel, u_eps_inf_rel, u_tau_rel, u_sdc_rel = 0.15, 0.15, 0.20, 0.25

# --- Geometry (unchanged demonstration case) ---
D0, d0 = 0.050, 0.010
u_D, u_d = 0.00005, 0.00003

# --- Instrument short-term noise (unchanged) ---
def uC(C): return np.sqrt((0.01*C)**2 + (0.01e-12)**2)
def uG(G): return np.sqrt((0.02*G)**2 + (2e-9)**2)

u_cal = 0.01  # calibration, unchanged

# --- Remount/reproducibility: NOW measured (gnejs, per frequency) replacing 0.5%/1% ---
u_remount_C = np.array([0.0309, 0.0145, 0.0104, 0.0102])   # from er' relstd between mountings
u_remount_G = np.array([0.1811, 0.2098, 0.1783, 0.1159])   # from er'' relstd between mountings

# --- Airgap (unchanged) ---
g0, u_g = 20e-6, 10e-6

def sample_material(n):
    eps_s = rng.normal(eps_s0, eps_s0*u_eps_s_rel, n)
    eps_inf = rng.normal(eps_inf0, eps_inf0*u_eps_inf_rel, n)
    tau = rng.lognormal(np.log(tau0), u_tau_rel, n)
    sdc = np.abs(rng.normal(sdc0, sdc0*u_sdc_rel, n))
    return eps_s, eps_inf, tau, sdc

def complex_eps(eps_s, eps_inf, tau, sdc, f):
    w = 2*np.pi*f
    eps = eps_inf + (eps_s-eps_inf)/(1+1j*w*tau) - 1j*sdc/(w*EPS0)
    return eps

def run_mc(n, freq_idx, enable):
    """enable: dict of booleans for which uncertainty sources are active."""
    f = freqs[freq_idx]
    w = 2*np.pi*f

    eps_s, eps_inf, tau, sdc = sample_material(n)
    if not enable.get('material', True):
        eps_s[:] = eps_s0; eps_inf[:] = eps_inf0; tau[:] = tau0; sdc[:] = sdc0
    eps_true = complex_eps(eps_s, eps_inf, tau, sdc, f)

    D = rng.normal(D0, u_D, n) if enable.get('geom', True) else np.full(n, D0)
    d = rng.normal(d0, u_d, n) if enable.get('geom', True) else np.full(n, d0)
    A = np.pi*D**2/4

    g = np.clip(rng.normal(g0, u_g, n), 0, None) if enable.get('airgap', True) else np.full(n, g0)
    Y_eff = 1j*w*EPS0*A/(g + d/eps_true)
    G_eff, C_eff = Y_eff.real, Y_eff.imag/w

    if enable.get('instrument', True):
        C_meas = rng.normal(C_eff, uC(np.abs(C_eff)))
        G_meas = rng.normal(G_eff, uG(np.abs(G_eff)))
    else:
        C_meas, G_meas = C_eff.copy(), G_eff.copy()

    if enable.get('cal', True):
        C_meas = C_meas*(1+rng.normal(0, u_cal, n))
        G_meas = G_meas*(1+rng.normal(0, u_cal, n))

    if enable.get('remount', True):
        C_meas = C_meas*(1+rng.normal(0, u_remount_C[freq_idx], n))
        G_meas = G_meas*(1+rng.normal(0, u_remount_G[freq_idx], n))

    # extraction uses nominal geometry with its own small uncertainty (independent draw)
    D_ext = rng.normal(D0, u_D, n) if enable.get('geom', True) else np.full(n, D0)
    d_ext = rng.normal(d0, u_d, n) if enable.get('geom', True) else np.full(n, d0)
    A_ext = np.pi*D_ext**2/4

    erp_hat = C_meas*d_ext/(EPS0*A_ext)
    erpp_hat = G_meas*d_ext/(w*A_ext)
    eps_hat = erp_hat - 1j*erpp_hat

    gamma = 1j*w*np.sqrt(MU0*EPS0*eps_hat)
    gamma = np.where(gamma.real < 0, -gamma, gamma)
    A_dBm = 8.685889638*gamma.real
    return A_dBm

sources = ['material', 'geom', 'instrument', 'cal', 'remount', 'airgap']

print(f"{'f':10s} {'total_std%':>10s}", *[f"{s:>12s}" for s in sources])
budget_rows = {}
for fi, lbl in enumerate(flabels):
    full = {s: True for s in sources}
    A_full = run_mc(N, fi, full)
    A0 = np.median(A_full)
    total_var = np.var(A_full)

    contribs = {}
    for s in sources:
        only = {k: (k == s) for k in sources}
        A_s = run_mc(N, fi, only)
        contribs[s] = np.var(A_s)
    total_indiv = sum(contribs.values())
    norm = {s: 100*contribs[s]/total_indiv for s in sources}
    budget_rows[lbl] = (100*np.sqrt(total_var)/A0, norm, A0)
    print(f"{lbl:10s} {100*np.sqrt(total_var)/A0:10.2f}", *[f"{norm[s]:12.2f}" for s in sources])

print()
for lbl, (relstd, norm, A0) in budget_rows.items():
    print(lbl, "median A=%.5f dB/m" % A0, "material=%.1f%%"%norm['material'], "instrument=%.1f%%"%norm['instrument'], "remount=%.1f%%"%norm['remount'], "airgap=%.1f%%"%norm['airgap'], "geom=%.1f%%"%norm['geom'], "cal=%.1f%%"%norm['cal'])
