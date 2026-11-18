"""
synthetic_nested_scheme_demo.py

Syntetisk demonstration av det nastlade matschemat i avsnitt
sec:exp_reproducerbarhet, byggd ovanpa v4-modellen
(synthetic_parallel_plate_uncertainty_v4.py).

Fragan: om man genomfor schemat (N upprepade avlasningar utan att
rora fixturen, pa M olika monteringar av SAMMA prov) pa ett syntetiskt
material dar G_measurement- och repeatability-variansen ar kand i
forvag, aterfar da en enkel nastlad variansuppdelning de kanda
varde na korrekt? Detta ar en metodverifiering, inte en mätning pa
riktiga prov, och motsvarar samma syfte som ovriga syntetiska exempel
i kapitel 5 (verifiera analysmetodiken innan egna upprepade
matningar utan ommontering finns tillgangliga).

Material, geometri, kalibrering och luftgap halls FIXERADE vid sina
nominella varden i varje realisation, sa att endast G_measurement
(kortsiktig instrumentosakerhet) och repeatability (atermontering)
bidrar, precis som det nastlade schemat ar konstruerat for att
isolera.
"""

import numpy as np

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi

SEED = 20261112
N_READINGS_PER_MOUNT = 5   # "3-5 upprepade avlasningar"
N_MOUNTS = 5
N_MC_FOR_TRUTH = 30000     # for att skatta de KANDA variansbidragen separat

rng = np.random.default_rng(SEED)

frequencies = np.array([1e5, 1e6, 1e7, 1e8], dtype=float)
frequency_labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]
omega = 2*np.pi*frequencies

EPS_S_NOM = 7.0
EPS_INF_NOM = 5.5
TAU_NOM = 2.0e-7
SIGMA_DC_NOM = 1.0e-4
MU_R = 1.0

def debye_eps_r(f_hz, eps_s, eps_inf, tau):
    w = 2*np.pi*np.asarray(f_hz, dtype=float)
    return eps_inf + (eps_s-eps_inf)/(1 + 1j*w*tau)

eps_true_nom = debye_eps_r(frequencies, EPS_S_NOM, EPS_INF_NOM, TAU_NOM)
eps_real_true_nom = np.real(eps_true_nom)
eps_loss_true_nom = -np.imag(eps_true_nom)
sigma_eff_true_nom = SIGMA_DC_NOM + omega*EPS0*eps_loss_true_nom

D_NOM = 50.0e-3
d_NOM = 10.0e-3

U_PHASE_RAD = np.deg2rad(0.02)

UNC = {
    "C_rel": 0.01,
    "C_abs_F": 0.01e-12,
    "G_abs_S": 2.0e-9,
    "repeat_C_rel": 0.005,
    "repeat_G_rel": 0.01,
}

def admittance_nogap(A, d, eps_real, sigma_eff):
    eps_star = eps_real - 1j*sigma_eff/(omega*EPS0)
    Y = 1j*omega*EPS0*A / (d/eps_star)
    return np.real(Y), np.imag(Y)/omega

A_NOM = np.pi*D_NOM**2/4.0
G_physical, C_physical = admittance_nogap(A_NOM, d_NOM, eps_real_true_nom, sigma_eff_true_nom)

def estimate_material_from_CG(C_meas, G_meas, D_est, d_est):
    A_est = np.pi*D_est**2/4.0
    eps_real_est = C_meas*d_est/(EPS0*A_est)
    sigma_eff_est = G_meas*d_est/A_est
    return eps_real_est, sigma_eff_est

def attenuation_db_per_m(eps_real, sigma_eff):
    eps_complex = np.asarray(eps_real, dtype=float).astype(complex)
    gamma = np.sqrt(1j*omega*MU0*MU_R*(sigma_eff + 1j*omega*EPS0*eps_complex))
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    return 8.685889638*np.real(gamma)

def draw_reading(G_mount, C_mount):
    """En kortsiktig avlasning (instrumentbrus) pa en given montering."""
    G_std = np.sqrt(
        (omega*C_physical*(1.0+(G_physical/(omega*C_physical))**2)*U_PHASE_RAD)**2
        + UNC["G_abs_S"]**2
    )
    C_std = np.sqrt((UNC["C_rel"]*C_physical)**2 + UNC["C_abs_F"]**2)
    G_meas = rng.normal(G_mount, G_std)
    C_meas = rng.normal(C_mount, C_std)
    eps_est, sigma_est = estimate_material_from_CG(C_meas, G_meas, D_NOM, d_NOM)
    return attenuation_db_per_m(eps_est, sigma_est)

def draw_mount():
    """En ny montering/atermontering (systematisk forskjutning for denna montering)."""
    G_mount = G_physical*rng.normal(1.0, UNC["repeat_G_rel"])
    C_mount = C_physical*rng.normal(1.0, UNC["repeat_C_rel"])
    return G_mount, C_mount

# ----------------------------------------------------------------------
# "KANDA" variansbidrag, skattade separat (samma metod som v4:s budget)
# ----------------------------------------------------------------------

def true_variance_G_measurement():
    out = np.empty((N_MC_FOR_TRUTH, len(frequencies)))
    for i in range(N_MC_FOR_TRUTH):
        out[i, :] = draw_reading(G_physical, C_physical)
    return np.var(out, axis=0, ddof=1)

def true_variance_repeatability():
    out = np.empty((N_MC_FOR_TRUTH, len(frequencies)))
    for i in range(N_MC_FOR_TRUTH):
        G_mount, C_mount = draw_mount()
        eps_est, sigma_est = estimate_material_from_CG(C_mount, G_mount, D_NOM, d_NOM)
        out[i, :] = attenuation_db_per_m(eps_est, sigma_est)
    return np.var(out, axis=0, ddof=1)

var_G_known = true_variance_G_measurement()
var_repeat_known = true_variance_repeatability()

# ----------------------------------------------------------------------
# SIMULERA DET NASTLADE SCHEMAT
# ----------------------------------------------------------------------

data = np.empty((N_MOUNTS, N_READINGS_PER_MOUNT, len(frequencies)))

for m in range(N_MOUNTS):
    G_mount, C_mount = draw_mount()
    for n in range(N_READINGS_PER_MOUNT):
        data[m, n, :] = draw_reading(G_mount, C_mount)

# ----------------------------------------------------------------------
# NASTLAD VARIANSUPPDELNING (klassisk envags random-effects-ANOVA)
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("SYNTETISK DEMONSTRATION AV DET NASTLADE MATSCHEMAT")
print("======================================================================")
print()
print(f"{N_MOUNTS} monteringar x {N_READINGS_PER_MOUNT} upprepade avlasningar per montering")
print()

for j, f in enumerate(frequencies):
    label = frequency_labels[j]
    x = data[:, :, j]  # (N_MOUNTS, N_READINGS_PER_MOUNT)

    mount_means = x.mean(axis=1)
    grand_mean = x.mean()

    # MS inom monteringar (instrumentets kortsiktiga repeterbarhet)
    ss_within = np.sum((x - mount_means[:, None])**2)
    df_within = N_MOUNTS*(N_READINGS_PER_MOUNT-1)
    ms_within = ss_within/df_within

    # MS mellan monteringar
    ss_between = N_READINGS_PER_MOUNT*np.sum((mount_means-grand_mean)**2)
    df_between = N_MOUNTS-1
    ms_between = ss_between/df_between

    # Variansuppdelning (standard envags random-effects-ANOVA)
    var_within_est = ms_within
    var_between_est = max((ms_between-ms_within)/N_READINGS_PER_MOUNT, 0.0)

    print(f"--- {label} ---")
    print(f"  Skattad instrumentvarians (inom montering):   {var_within_est:.4e}  (kand G_measurement-varians: {var_G_known[j]:.4e})")
    print(f"  Skattad atermonteringsvarians (mellan mont.): {var_between_est:.4e}  (kand repeatability-varians: {var_repeat_known[j]:.4e})")
    rel_err_within = 100*(var_within_est-var_G_known[j])/var_G_known[j]
    rel_err_between = 100*(var_between_est-var_repeat_known[j])/var_repeat_known[j] if var_repeat_known[j] > 0 else float('nan')
    print(f"  Relativ avvikelse: inom={rel_err_within:+.1f} %, mellan={rel_err_between:+.1f} %")
    print()

print("Klart.")
