
"""
synthetic_parallel_plate_uncertainty_v2.py

Utvidgad syntetisk UQ för parallellplattsfixtur.

Alla osäkerhetsvärden är fingerade och används endast för metoddemonstration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi

SEED = 20260906
N_MC = 30000
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------
# FREKVENSER
# ----------------------------------------------------------------------

frequencies = np.array([1e5, 1e6, 1e7, 1e8], dtype=float)
frequency_labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]
omega = 2*np.pi*frequencies

# ----------------------------------------------------------------------
# SYNTETISKT MATERIAL
# ----------------------------------------------------------------------

eps_s = 7.0
eps_inf = 5.5
tau = 2.0e-7
sigma_dc = 1.0e-4
mu_r = 1.0

def debye_eps_r(f_hz):
    w = 2*np.pi*np.asarray(f_hz, dtype=float)
    return eps_inf + (eps_s-eps_inf)/(1 + 1j*w*tau)

eps_true = debye_eps_r(frequencies)
eps_real_true = np.real(eps_true)
eps_loss_true = -np.imag(eps_true)
sigma_eff_true = sigma_dc + omega*EPS0*eps_loss_true

# ----------------------------------------------------------------------
# NOMINELL GEOMETRI
# ----------------------------------------------------------------------

D_NOM = 50.0e-3
d_NOM = 10.0e-3
A_NOM = np.pi*D_NOM**2/4.0

# ----------------------------------------------------------------------
# FINGERADE STANDARDOSÄKERHETER
# ----------------------------------------------------------------------

UNC = {
    "u_D_m": 0.05e-3,
    "u_d_m": 0.03e-3,
    "C_rel": 0.01,
    "C_abs_F": 0.01e-12,
    "G_rel": 0.02,
    "G_abs_S": 2.0e-9,
    "cal_rel": 0.01,
    "repeat_C_rel": 0.005,
    "repeat_G_rel": 0.01,
    "gap_mean_m": 20e-6,
    "gap_std_m": 10e-6,
}

# ----------------------------------------------------------------------
# FYSIKMODELLER
# ----------------------------------------------------------------------

def capacitance_with_gap(A, d, eps_r_real, gap):
    """
    Idealiserad seriekapacitans för prov + totalt luftgap.
    """
    return EPS0*A / (gap + d/eps_r_real)

def estimate_material_from_CG(C_meas, G_meas, D_est, d_est):
    """
    Invertera ideal parallellplattmodell, dvs analysen antar inget luftgap.
    """
    A_est = np.pi*D_est**2/4.0
    eps_real_est = C_meas*d_est/(EPS0*A_est)
    sigma_eff_est = G_meas*d_est/A_est
    return eps_real_est, sigma_eff_est

def attenuation_db_per_m(eps_real, sigma_eff):
    """
    eps_r' + sigma_eff -> gamma -> dB/m.
    """
    eps_complex = np.asarray(eps_real, dtype=float).astype(complex)
    gamma = np.sqrt(
        1j*omega*MU0*mu_r
        * (sigma_eff + 1j*omega*EPS0*eps_complex)
    )
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    return 8.685889638*np.real(gamma)

A_reference = attenuation_db_per_m(eps_real_true, sigma_eff_true)

# ----------------------------------------------------------------------
# MONTE CARLO-FUNKTION
# ----------------------------------------------------------------------

def run_mc(active_sources):
    """
    Kör Monte Carlo med endast de osäkerhetskällor som anges i active_sources.
    """
    out = np.empty((N_MC, len(frequencies)))

    for i in range(N_MC):

        # Geometri
        D_i = rng.normal(D_NOM, UNC["u_D_m"]) if "diameter" in active_sources else D_NOM
        d_i = rng.normal(d_NOM, UNC["u_d_m"]) if "thickness" in active_sources else d_NOM
        A_i = np.pi*D_i**2/4.0

        # Luftgap
        if "gap" in active_sources:
            gap_i = max(rng.normal(UNC["gap_mean_m"], UNC["gap_std_m"]), 0.0)
        else:
            gap_i = 0.0

        # Fysisk kapacitans och konduktans
        C_physical = capacitance_with_gap(A_i, d_i, eps_real_true, gap_i)
        G_physical = sigma_eff_true*A_i/d_i

        # Instrumentfel i C
        if "C_measurement" in active_sources:
            C_std = np.sqrt((UNC["C_rel"]*C_physical)**2 + UNC["C_abs_F"]**2)
            C_meas = rng.normal(C_physical, C_std)
        else:
            C_meas = C_physical.copy()

        # Instrumentfel i G
        if "G_measurement" in active_sources:
            G_std = np.sqrt((UNC["G_rel"]*G_physical)**2 + UNC["G_abs_S"]**2)
            G_meas = rng.normal(G_physical, G_std)
        else:
            G_meas = G_physical.copy()

        # Kalibreringsfaktor
        if "calibration" in active_sources:
            cal = rng.normal(1.0, UNC["cal_rel"])
            C_meas *= cal
            G_meas *= cal

        # Återmontering / reproducerbarhet
        if "repeatability" in active_sources:
            C_meas *= rng.normal(1.0, UNC["repeat_C_rel"])
            G_meas *= rng.normal(1.0, UNC["repeat_G_rel"])

        # Analys med ideal modell
        eps_est, sigma_est = estimate_material_from_CG(C_meas, G_meas, D_i, d_i)

        # Slutstorhet
        out[i, :] = attenuation_db_per_m(eps_est, sigma_est)

    return out

# ----------------------------------------------------------------------
# FULL MONTE CARLO
# ----------------------------------------------------------------------

sources = [
    "diameter",
    "thickness",
    "C_measurement",
    "G_measurement",
    "calibration",
    "repeatability",
    "gap",
]

A_full = run_mc(set(sources))

q025_full, q50_full, q975_full = np.quantile(
    A_full, [0.025, 0.50, 0.975], axis=0
)
var_full = np.var(A_full, axis=0, ddof=1)

# ----------------------------------------------------------------------
# EN KÄLLA I TAGET -> UNCERTAINTY BUDGET
# ----------------------------------------------------------------------

individual_variances = {}

for source in sources:
    A_i = run_mc({source})
    individual_variances[source] = np.var(A_i, axis=0, ddof=1)

rows = []

for j, f in enumerate(frequencies):
    sum_individual = sum(individual_variances[s][j] for s in sources)

    for source in sources:
        v = individual_variances[source][j]

        raw = 100.0*v/var_full[j] if var_full[j] > 0 else np.nan
        normalized = 100.0*v/sum_individual if sum_individual > 0 else np.nan

        rows.append({
            "frequency_Hz": f,
            "frequency_label": frequency_labels[j],
            "source": source,
            "variance": v,
            "raw_variance_contribution_percent": raw,
            "normalized_budget_percent": normalized,
        })

budget = pd.DataFrame(rows)
budget.to_csv("synthetic_parallel_plate_uq_budget.csv", index=False)

summary = pd.DataFrame({
    "frequency_Hz": frequencies,
    "frequency_label": frequency_labels,
    "reference_dB_per_m": A_reference,
    "median_dB_per_m": q50_full,
    "p2p5_dB_per_m": q025_full,
    "p97p5_dB_per_m": q975_full,
})

summary.to_csv("synthetic_parallel_plate_uq_summary.csv", index=False)

# ----------------------------------------------------------------------
# TERMINALUTSKRIFT
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("UTVIDGAD SYNTHETISK UQ – PARALLELLPLATTSFIXTUR")
print("======================================================================")
print()
print("OBS: samtliga osäkerhetsvärden är fingerade.")
print()

for j, f in enumerate(frequencies):

    print(f"--- {frequency_labels[j]} ---")
    print(f"Referens = {A_reference[j]:.6f} dB/m")
    print(
        f"Full MC: median={q50_full[j]:.6f}, "
        f"95%=[{q025_full[j]:.6f}, {q975_full[j]:.6f}] dB/m"
    )

    subset = budget[budget["frequency_Hz"] == f].copy()
    subset = subset.sort_values("normalized_budget_percent", ascending=False)

    print()
    for _, row in subset.iterrows():
        print(
            f"{row['source']:15s} | "
            f"budget = {row['normalized_budget_percent']:6.2f}% | "
            f"raw/full = {row['raw_variance_contribution_percent']:6.2f}%"
        )

    print(
        "Sum raw/full = "
        f"{subset['raw_variance_contribution_percent'].sum():.2f}%"
    )
    print()

# ----------------------------------------------------------------------
# FIGUR: DÄMPNING + 95 %-INTERVALL
# ----------------------------------------------------------------------

plt.figure(figsize=(8.2, 4.8))
plt.semilogx(frequencies, A_reference, marker="o", label="Referens")
plt.semilogx(frequencies, q50_full, marker="o", label="Monte Carlo-median")
plt.fill_between(
    frequencies, q025_full, q975_full,
    alpha=0.25, label="95 % intervall"
)
plt.xlabel("Frekvens [Hz]")
plt.ylabel("Materialdämpning [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_parallel_plate_uq_extended.png", dpi=200)
plt.close()

# ----------------------------------------------------------------------
# FIGUR: NORMALISERAD UNCERTAINTY BUDGET
# ----------------------------------------------------------------------

pivot = budget.pivot(
    index="frequency_label",
    columns="source",
    values="normalized_budget_percent"
)
pivot = pivot.reindex(frequency_labels)

ax = pivot.plot(kind="bar", stacked=True, figsize=(9.0, 5.2))
ax.set_xlabel("Frekvens")
ax.set_ylabel("Normaliserad uncertainty budget [%]")
ax.set_ylim(0, 100)
ax.legend(title="Osäkerhetskälla", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    "synthetic_parallel_plate_uq_budget.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("Klart.")
print("Skapade filer:")
print("  synthetic_parallel_plate_uq_summary.csv")
print("  synthetic_parallel_plate_uq_budget.csv")
print("  synthetic_parallel_plate_uq_extended.png")
print("  synthetic_parallel_plate_uq_budget.png")
