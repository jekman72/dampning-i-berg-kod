
"""
synthetic_parallel_plate_uncertainty_v3.py

Korrigerad utvidgad syntetisk UQ for parallellplattsfixtur.

Andringar mot v2 (se extern granskning 2026-11-11):
  1. Materialosakerheterna (eps_s, eps_inf, tau, sigma_dc) samplas nu
     per realisation, i stallet for att vara fixerade konstanter.
     eps_s, eps_inf: normalfordelning. tau, sigma_dc: lognormalfordelning
     (CV-parametriserad sa relativa standardosakerheten blir den angivna).
  2. Geometrin som anvands for att GENERERA den fysiska C/G halls fixerad
     vid nominellt varde (representerar ett valkant referensprov), medan
     geometrin som anvands i INVERSIONEN perturberas separat med sin egen
     matosakerhet. Detta kopplar bort det tidigare artefaktet dar samma
     slumptal anvandes for bade generering och inversion, vilket fick
     geometribidraget att ta ut sig sjalvt (<0.01 % i v2).

Alla osakerhetsvarden ar fingerade och anvands endast for metoddemonstration.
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
# SYNTETISKT MATERIAL (nominella varden, tabell "synthetic_uq_parameters")
# ----------------------------------------------------------------------

EPS_S_NOM = 7.0
EPS_INF_NOM = 5.5
TAU_NOM = 2.0e-7
SIGMA_DC_NOM = 1.0e-4
MU_R = 1.0

MATERIAL_REL_UNC = {
    "eps_s": 0.05,
    "eps_inf": 0.05,
    "tau": 0.20,
    "sigma_dc": 0.25,
}

def debye_eps_r(f_hz, eps_s, eps_inf, tau):
    w = 2*np.pi*np.asarray(f_hz, dtype=float)
    return eps_inf + (eps_s-eps_inf)/(1 + 1j*w*tau)

eps_true_nom = debye_eps_r(frequencies, EPS_S_NOM, EPS_INF_NOM, TAU_NOM)
eps_real_true_nom = np.real(eps_true_nom)
eps_loss_true_nom = -np.imag(eps_true_nom)
sigma_eff_true_nom = SIGMA_DC_NOM + omega*EPS0*eps_loss_true_nom

# ----------------------------------------------------------------------
# NOMINELL GEOMETRI
# ----------------------------------------------------------------------

D_NOM = 50.0e-3
d_NOM = 10.0e-3
A_NOM = np.pi*D_NOM**2/4.0

# ----------------------------------------------------------------------
# FINGERADE STANDARDOSAKERHETER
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
# HJALPFUNKTIONER FOR SAMPLING
# ----------------------------------------------------------------------

def sample_lognormal_cv(nominal, cv, size=None):
    """
    Samplar en lognormalfordelad storhet med medianvarde = nominal
    och variationskoefficient (relativ standardosakerhet) = cv.
    """
    sigma_ln = np.sqrt(np.log(1.0 + cv**2))
    mu_ln = np.log(nominal)
    return np.exp(rng.normal(mu_ln, sigma_ln, size=size))

# ----------------------------------------------------------------------
# FYSIKMODELLER
# ----------------------------------------------------------------------

def capacitance_with_gap(A, d, eps_r_real, gap):
    """
    Idealiserad seriekapacitans for prov + totalt luftgap.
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
        1j*omega*MU0*MU_R
        * (sigma_eff + 1j*omega*EPS0*eps_complex)
    )
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    return 8.685889638*np.real(gamma)

A_reference = attenuation_db_per_m(eps_real_true_nom, sigma_eff_true_nom)

# ----------------------------------------------------------------------
# MONTE CARLO-FUNKTION
# ----------------------------------------------------------------------

def run_mc(active_sources):
    """
    Kor Monte Carlo med endast de osakerhetskallor som anges i active_sources.

    "material" paverkar den FYSISKA (sanna) C/G, eftersom materialet ar
    en egenskap hos det prov som faktiskt mats.

    "diameter"/"thickness" paverkar bara den UPPMATTA geometrin som gar in
    i inversionen, inte den geometri som anvands for att generera den
    fysiska C/G (den halls vid nominellt varde, dvs ett valkant referensprov).
    """
    out = np.empty((N_MC, len(frequencies)))

    for i in range(N_MC):

        # --- Material (paverkar den fysiska C/G) ---
        if "material" in active_sources:
            eps_s_i = rng.normal(EPS_S_NOM, MATERIAL_REL_UNC["eps_s"]*EPS_S_NOM)
            eps_inf_i = rng.normal(EPS_INF_NOM, MATERIAL_REL_UNC["eps_inf"]*EPS_INF_NOM)
            tau_i = sample_lognormal_cv(TAU_NOM, MATERIAL_REL_UNC["tau"])
            sigma_dc_i = sample_lognormal_cv(SIGMA_DC_NOM, MATERIAL_REL_UNC["sigma_dc"])
        else:
            eps_s_i, eps_inf_i, tau_i, sigma_dc_i = (
                EPS_S_NOM, EPS_INF_NOM, TAU_NOM, SIGMA_DC_NOM
            )

        eps_true_i = debye_eps_r(frequencies, eps_s_i, eps_inf_i, tau_i)
        eps_real_true_i = np.real(eps_true_i)
        eps_loss_true_i = -np.imag(eps_true_i)
        sigma_eff_true_i = sigma_dc_i + omega*EPS0*eps_loss_true_i

        # --- Geometri som genererar den FYSISKA C/G (fixerad, kant provgeometri) ---
        D_true = D_NOM
        d_true = d_NOM
        A_true = np.pi*D_true**2/4.0

        # --- Luftgap ---
        if "gap" in active_sources:
            gap_i = max(rng.normal(UNC["gap_mean_m"], UNC["gap_std_m"]), 0.0)
        else:
            gap_i = 0.0

        # Fysisk kapacitans och konduktans (sant material + sann geometri)
        C_physical = capacitance_with_gap(A_true, d_true, eps_real_true_i, gap_i)
        G_physical = sigma_eff_true_i*A_true/d_true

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

        # Atermontering / reproducerbarhet
        if "repeatability" in active_sources:
            C_meas *= rng.normal(1.0, UNC["repeat_C_rel"])
            G_meas *= rng.normal(1.0, UNC["repeat_G_rel"])

        # --- Geometri som anvands i INVERSIONEN (uppmatt, oberoende av D_true/d_true) ---
        D_est = rng.normal(D_NOM, UNC["u_D_m"]) if "diameter" in active_sources else D_NOM
        d_est = rng.normal(d_NOM, UNC["u_d_m"]) if "thickness" in active_sources else d_NOM

        # Analys med ideal modell
        eps_est, sigma_est = estimate_material_from_CG(C_meas, G_meas, D_est, d_est)

        # Slutstorhet
        out[i, :] = attenuation_db_per_m(eps_est, sigma_est)

    return out

# ----------------------------------------------------------------------
# FULL MONTE CARLO
# ----------------------------------------------------------------------

sources = [
    "material",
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
# EN KALLA I TAGET -> UNCERTAINTY BUDGET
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
budget.to_csv("synthetic_parallel_plate_uq_budget_v3.csv", index=False)

summary = pd.DataFrame({
    "frequency_Hz": frequencies,
    "frequency_label": frequency_labels,
    "reference_dB_per_m": A_reference,
    "median_dB_per_m": q50_full,
    "p2p5_dB_per_m": q025_full,
    "p97p5_dB_per_m": q975_full,
})

summary.to_csv("synthetic_parallel_plate_uq_summary_v3.csv", index=False)

# ----------------------------------------------------------------------
# TERMINALUTSKRIFT
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("KORRIGERAD SYNTETISK UQ - PARALLELLPLATTSFIXTUR (v3)")
print("======================================================================")
print()
print("OBS: samtliga osakerhetsvarden ar fingerade.")
print()

for j, f in enumerate(frequencies):

    print(f"--- {frequency_labels[j]} ---")
    print(f"Referens = {A_reference[j]:.6f} dB/m")
    rel_halfwidth = 100.0*(q975_full[j]-q025_full[j])/2.0/q50_full[j]
    print(
        f"Full MC: median={q50_full[j]:.6f}, "
        f"95%=[{q025_full[j]:.6f}, {q975_full[j]:.6f}] dB/m "
        f"(relativ halvbredd {rel_halfwidth:.1f} %)"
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
# FIGUR: DAMPNING + 95 %-INTERVALL
# ----------------------------------------------------------------------

plt.figure(figsize=(8.2, 4.8))
plt.semilogx(frequencies, A_reference, marker="o", label="Referens")
plt.semilogx(frequencies, q50_full, marker="o", label="Monte Carlo-median")
plt.fill_between(
    frequencies, q025_full, q975_full,
    alpha=0.25, label="95 % intervall"
)
plt.xlabel("Frekvens [Hz]")
plt.ylabel("Materialdampning [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_parallel_plate_uq_extended_v3.png", dpi=200)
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
ax.legend(title="Osakerhetskalla", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(
    "synthetic_parallel_plate_uq_budget_v3.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("Klart.")
print("Skapade filer:")
print("  synthetic_parallel_plate_uq_summary_v3.csv")
print("  synthetic_parallel_plate_uq_budget_v3.csv")
print("  synthetic_parallel_plate_uq_extended_v3.png")
print("  synthetic_parallel_plate_uq_budget_v3.png")
