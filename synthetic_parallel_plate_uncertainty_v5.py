
"""
synthetic_parallel_plate_uncertainty_v5.py

Vidare korrigerad syntetisk UQ for parallellplattsfixtur.

Andring mot v4 (se extern granskning 4, 2026-11-16):
  3. eps_s och eps_inf samplades tidigare OBEROENDE med 5 % vardera.
     Eftersom det ar skillnaden delta_eps = eps_s - eps_inf (bara 1.5
     av nominella eps_s=7.0, eps_inf=5.5) som driver den dispersiva
     forlusttermen vid hogre frekvenser, forstarks tva oberoende 5 %-fel
     till en effektiv osakerhet i delta_eps pa ca 78 %, och ca 10 % av
     realisationerna far delta_eps < 0 (fysikaliskt omojligt, negativ
     relaxationsforlust). Detta ar en parametriseringseffekt, inte ett
     oberoende matresultat. Har samplas i stallet eps_inf (5 %, som
     tidigare) och delta_eps (20 %, ny, oberoende parameter) direkt,
     och eps_s = eps_inf + delta_eps harleds. Ingen klippning mot
     negativa varden behovs eftersom delta_eps da alltid forblir > 0
     for rimliga realisationer.

Andringar mot v3 (se extern granskning 2026-11-11, andra omgangen):
  1. Luftgapet generaliseras till komplex admittans (tidigare paverkade
     gapet bara C via en ren realvardesmodell, med ingen motsvarande
     korrektion for G). Den nya modellen ar den direkta komplexa
     generaliseringen av samma seriekopplade kapacitansmodell (tidigare
     ekvation 31), med ε* = ε_r' - jσ_eff/(ωε0) i stallet for bara ε_r'.
     Verifierad mot extern granskning: ger -1.6 till -3.3 % bias i
     A_dB/m for samma gapfordelning som tidigare, samma tecken och
     storleksordning som den oberoende FEM-analysen (som visar
     underskattning i samtliga fall), till skillnad fran v3 dar gapet
     bara paverkade C och gav en bias med FEL TECKEN (+0.25 till
     +0.56 %, dvs overskattning).
  2. G-matningens osakerhet modelleras nu som ett ABSOLUT fel i
     forlustvinkeln (tan delta), i stallet for ett konstant RELATIVT
     fel pa 2 % oberoende av frekvens. Den tidigare modellen
     motsvarade helt orealistiska, frekvensberoende krav pa
     instrumentets fasupplosning (0.38 grader vid 100 kHz ner till
     0.006 grader vid 100 MHz for samma 2 %-antagande). Den nya
     modellen antar i stallet en konstant ABSOLUT fasvinkel-/
     forlustvinkelupplosning pa 0.02 grader, samma instrumentantagande
     som anvands i den koaxiala metodgransstudien ("optimistic"-
     scenariot), sa att de tva syntetiska fallen blir jamforbara.

Alla osakerhetsvarden ar fortfarande antagna och anvands endast for
metoddemonstration.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi

SEED = 20260906
N_MC = 300000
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

EPS_S_NOM = 6.31
EPS_INF_NOM = 5.76
TAU_NOM = 2.04e-7
SIGMA_DC_NOM = 2.1e-6
MU_R = 1.0

DELTA_EPS_NOM = EPS_S_NOM - EPS_INF_NOM

MATERIAL_REL_UNC = {
    "eps_inf": 0.05,
    "delta_eps": 0.20,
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
# ANTAGNA STANDARDOSAKERHETER
# ----------------------------------------------------------------------

U_PHASE_RAD = np.deg2rad(0.02)  # samma instrumentantagande som koaxstudiens "optimistic"

UNC = {
    "u_D_m": 0.05e-3,
    "u_d_m": 0.03e-3,
    "C_rel": 0.01,
    "C_abs_F": 0.01e-12,
    "G_abs_S": 2.0e-9,
    "cal_rel": 0.01,
    "repeat_C_rel": np.array([0.031, 0.015, 0.010, 0.010]),
    "repeat_G_rel": np.array([0.181, 0.210, 0.178, 0.116]),
    "gap_mean_m": 20e-6,
    "gap_std_m": 10e-6,
}

# ----------------------------------------------------------------------
# HJALPFUNKTIONER FOR SAMPLING
# ----------------------------------------------------------------------

def sample_lognormal_cv(nominal, cv, size=None):
    sigma_ln = np.sqrt(np.log(1.0 + cv**2))
    mu_ln = np.log(nominal)
    return np.exp(rng.normal(mu_ln, sigma_ln, size=size))

# ----------------------------------------------------------------------
# FYSIKMODELLER
# ----------------------------------------------------------------------

def admittance_with_gap(A, d, eps_real, sigma_eff, gap):
    """
    Generaliserad komplex admittans for provskikt + luftgap i serie.
    Komplex generalisering av den tidigare realvardesmodellen
    (ekv. 31), med epsilon* = eps_real - j*sigma_eff/(omega*eps0)
    i stallet for bara eps_real. Reducerar till tidigare modeller i
    gransfallen gap->0 (ren material-admittans) respektive
    sigma_eff->0 (ren realvardeskapacitans med gap).
    """
    eps_star = eps_real - 1j*sigma_eff/(omega*EPS0)
    Y = 1j*omega*EPS0*A / (gap + d/eps_star)
    return np.real(Y), np.imag(Y)/omega  # (G, C)

def estimate_material_from_CG(C_meas, G_meas, D_est, d_est):
    """
    Invertera ideal parallellplattmodell, dvs analysen antar inget luftgap.
    """
    A_est = np.pi*D_est**2/4.0
    eps_real_est = C_meas*d_est/(EPS0*A_est)
    sigma_eff_est = G_meas*d_est/A_est
    return eps_real_est, sigma_eff_est

def attenuation_db_per_m(eps_real, sigma_eff):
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
    out = np.empty((N_MC, len(frequencies)))

    for i in range(N_MC):

        # --- Material (paverkar den fysiska C/G) ---
        if "material" in active_sources:
            eps_inf_i = rng.normal(EPS_INF_NOM, MATERIAL_REL_UNC["eps_inf"]*EPS_INF_NOM)
            delta_eps_i = rng.normal(DELTA_EPS_NOM, MATERIAL_REL_UNC["delta_eps"]*DELTA_EPS_NOM)
            eps_s_i = eps_inf_i + delta_eps_i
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

        # --- Luftgap (nu med komplex generalisering, paverkar bade C och G) ---
        if "gap" in active_sources:
            gap_i = max(rng.normal(UNC["gap_mean_m"], UNC["gap_std_m"]), 0.0)
        else:
            gap_i = 0.0

        G_physical, C_physical = admittance_with_gap(
            A_true, d_true, eps_real_true_i, sigma_eff_true_i, gap_i
        )

        # Instrumentfel i C (ofordrat mot v3)
        if "C_measurement" in active_sources:
            C_std = np.sqrt((UNC["C_rel"]*C_physical)**2 + UNC["C_abs_F"]**2)
            C_meas = rng.normal(C_physical, C_std)
        else:
            C_meas = C_physical.copy() if hasattr(C_physical, "copy") else C_physical

        # Instrumentfel i G: absolut forlustvinkelfel + absolut brusgolv
        if "G_measurement" in active_sources:
            # Linjarisering kring den fysiska arbetspunkten:
            # G = omega*C*tan(delta) => dG/d(delta) = omega*C*sec(delta)^2
            tan_delta = G_physical/(omega*C_physical)
            sec2_delta = 1.0 + tan_delta**2
            G_std_phase = omega*C_physical*sec2_delta*U_PHASE_RAD
            G_std = np.sqrt(G_std_phase**2 + UNC["G_abs_S"]**2)
            G_meas = rng.normal(G_physical, G_std)
        else:
            G_meas = G_physical.copy() if hasattr(G_physical, "copy") else G_physical

        # Kalibreringsfaktor
        if "calibration" in active_sources:
            cal = rng.normal(1.0, UNC["cal_rel"])
            C_meas = C_meas*cal
            G_meas = G_meas*cal

        # Atermontering / reproducerbarhet
        if "repeatability" in active_sources:
            C_meas = C_meas*rng.normal(1.0, UNC["repeat_C_rel"])
            G_meas = G_meas*rng.normal(1.0, UNC["repeat_G_rel"])

        # --- Geometri som anvands i INVERSIONEN (uppmatt, oberoende av D_true/d_true) ---
        D_est = rng.normal(D_NOM, UNC["u_D_m"]) if "diameter" in active_sources else D_NOM
        d_est = rng.normal(d_NOM, UNC["u_d_m"]) if "thickness" in active_sources else d_NOM

        eps_est, sigma_est = estimate_material_from_CG(C_meas, G_meas, D_est, d_est)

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
budget.to_csv("synthetic_parallel_plate_uq_budget_v5.csv", index=False)

summary = pd.DataFrame({
    "frequency_Hz": frequencies,
    "frequency_label": frequency_labels,
    "reference_dB_per_m": A_reference,
    "median_dB_per_m": q50_full,
    "p2p5_dB_per_m": q025_full,
    "p97p5_dB_per_m": q975_full,
})

summary.to_csv("synthetic_parallel_plate_uq_summary_v5.csv", index=False)

# ----------------------------------------------------------------------
# TERMINALUTSKRIFT
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("KORRIGERAD SYNTETISK UQ - PARALLELLPLATTSFIXTUR (v5, delta_eps)")
print("======================================================================")
print()
print("OBS: samtliga osakerhetsvarden ar antagna.")
print(f"Antagen absolut fasvinkel-/forlustvinkelupplosning: {np.rad2deg(U_PHASE_RAD):.3f} grader")
print()

for j, f in enumerate(frequencies):

    print(f"--- {frequency_labels[j]} ---")
    print(f"Referens = {A_reference[j]:.6f} dB/m")
    rel_halfwidth = 100.0*(q975_full[j]-q025_full[j])/2.0/q50_full[j]
    bias_pct = 100.0*(q50_full[j]-A_reference[j])/A_reference[j]
    print(
        f"Full MC: median={q50_full[j]:.6f}, "
        f"95%=[{q025_full[j]:.6f}, {q975_full[j]:.6f}] dB/m "
        f"(relativ halvbredd {rel_halfwidth:.1f} %, bias {bias_pct:+.2f} %)"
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
plt.savefig("synthetic_parallel_plate_uq_extended_v5.png", dpi=200)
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
    "synthetic_parallel_plate_uq_budget_v5.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("Klart.")
print("Skapade filer:")
print("  synthetic_parallel_plate_uq_summary_v5.csv")
print("  synthetic_parallel_plate_uq_budget_v5.csv")
print("  synthetic_parallel_plate_uq_extended_v5.png")
print("  synthetic_parallel_plate_uq_budget_v5.png")
