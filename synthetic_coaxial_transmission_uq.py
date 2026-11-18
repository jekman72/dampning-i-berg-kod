"""
synthetic_coaxial_transmission_uq.py
====================================

SYNTETISK UQ FÖR KOAXIAL TRANSMISSIONS-/REFLEKTIONSMÄTNING MED VNA.

Syfte
-----
Detta är ett komplement till parallellplattsfixturen.

Mätkedjan är nu helt annorlunda:

    prov + koaxial geometri
            |
            v
       S11(f), S21(f)
            |
            v
    transmission/reflection-inversion
            |
            v
       eps_r*(f)
            |
            v
       gamma(f)
            |
            v
       dB/m
            |
            v
    uncertainty budget

Vi använder en syntetisk koaxial TEM-sektion med ett homogent materialprov.
S-parametrarna genereras från en känd materialmodell och inverteras därefter
med en Nicolson-Ross-Weir-liknande transmission/reflection-procedur.

Alla geometriska och osäkerhetsmässiga värden är FINGERADE.
De ska senare ersättas med verklig fixturgeometri och VNA-specifikationer.

Särskilt viktigt:
Ett radialt luftgap mellan provets utsida och ytterledaren modelleras
fysikaliskt som ett tvåskikts koaxialt dielektrikum. Inversionen antar
däremot ett homogent prov. Därmed blir luftgapet ett modell-/biasfel.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# KONSTANTER
# ----------------------------------------------------------------------

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)

SEED = 20260907
N_MC = 20000
rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
# STEG 1 – FREKVENSER
# ----------------------------------------------------------------------

frequencies = np.array([1e5, 1e6, 1e7, 1e8], dtype=float)
frequency_labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]
omega = 2.0 * np.pi * frequencies
k0 = omega / C0


# ----------------------------------------------------------------------
# STEG 2 – SYNTETISKT MATERIAL
# ----------------------------------------------------------------------
#
# Samma syntetiska Debye-material som i våra tidigare analyser.

EPS_S = 7.0
EPS_INF = 5.5
TAU = 2.0e-7
SIGMA_DC = 1.0e-4
MU_R = 1.0


def material_eps_complex(f_hz):
    """
    Komplex relativ permittivitet inklusive DC-konduktivitet.

    Teckenkonvention:
        eps_r* = eps_r' - j eps_r''

    Ledningsförlust förs in som:
        -j sigma/(omega eps0)
    """
    f_hz = np.asarray(f_hz, dtype=float)
    w = 2.0 * np.pi * f_hz

    eps_debye = (
        EPS_INF
        + (EPS_S - EPS_INF) / (1.0 + 1j * w * TAU)
    )

    return eps_debye - 1j * SIGMA_DC / (w * EPS0)


EPS_TRUE = material_eps_complex(frequencies)


# ----------------------------------------------------------------------
# STEG 3 – SYNTETISK KOAXIAL GEOMETRI
# ----------------------------------------------------------------------
#
# a = innerledarens radie
# b = ytterledarens innerradie
# L = provlängd
#
# b/a väljs ungefär som en 50-ohms luftfylld koaxialledning.

A_RAD = 3.00e-3       # [m]
B_RAD = 6.90e-3       # [m]
L_NOM = 20.0e-3       # [m]

# Karakteristisk impedans hos luftfylld referenskoax.
Z0 = (
    (1.0 / (2.0 * np.pi))
    * np.sqrt(MU0 / EPS0)
    * np.log(B_RAD / A_RAD)
)


# ----------------------------------------------------------------------
# STEG 4 – MODELL FÖR RADIALT LUFTGAP
# ----------------------------------------------------------------------
#
# Antag att provet fyller:
#     a < r < b-g
#
# och att ett tunt luftskikt finns:
#     b-g < r < b
#
# För en TEM-koaxial struktur kan skikten behandlas exakt via den
# radiella kapacitansen. Vi definierar en ekvivalent komplex eps_r
# som ger samma kapacitans som den tvåskiktade geometrin.

def effective_eps_with_outer_gap(eps_sample, gap_m):
    """
    Ekvivalent komplex relativ permittivitet för prov + radialt luftgap
    vid ytterledaren.

    gap_m kan vara ett tal.
    """
    gap_m = max(float(gap_m), 0.0)

    if gap_m == 0.0:
        return eps_sample.copy()

    r_interface = B_RAD - gap_m

    # Skydda mot orimligt stort gap.
    if r_interface <= A_RAD:
        raise ValueError("Radialt gap är större än det tillgängliga provområdet.")

    ln_total = np.log(B_RAD / A_RAD)
    ln_sample = np.log(r_interface / A_RAD)
    ln_air = np.log(B_RAD / r_interface)

    # Från seriekopplad radiell kapacitans:
    #
    # eps_eff = ln(b/a) /
    #           [ ln((b-g)/a)/eps_sample + ln(b/(b-g))/1 ]
    return ln_total / (ln_sample / eps_sample + ln_air)


# ----------------------------------------------------------------------
# STEG 5 – FRÅN eps* TILL S11 OCH S21
# ----------------------------------------------------------------------
#
# Homogen TEM-sektion med längd L mellan två luftfyllda koaxialportar.
#
# För mu_r=1:
#   gamma = j k0 sqrt(eps_r*)
#   Zc    = Z0 / sqrt(eps_r*)
#
# ABCD för en transmissionsledning:
#   A=D=cosh(gamma L)
#   B=Zc sinh(gamma L)
#   C=sinh(gamma L)/Zc
#
# Därefter omvandlas ABCD -> S-parametrar med referensimpedans Z0.

def sparams_from_eps(eps_complex, length_m):
    eps_complex = np.asarray(eps_complex, dtype=complex)

    root_eps = np.sqrt(eps_complex)

    # Välj gren med positiv realdel.
    root_eps = np.where(np.real(root_eps) < 0, -root_eps, root_eps)

    gamma = 1j * k0 * root_eps
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)

    Zc = Z0 / root_eps

    A = np.cosh(gamma * length_m)
    B = Zc * np.sinh(gamma * length_m)
    C = np.sinh(gamma * length_m) / Zc
    D = A

    den = A + B/Z0 + C*Z0 + D

    S11 = (A + B/Z0 - C*Z0 - D) / den
    S21 = 2.0 / den

    return S11, S21


S11_TRUE, S21_TRUE = sparams_from_eps(EPS_TRUE, L_NOM)


# ----------------------------------------------------------------------
# STEG 6 – TRANSMISSION/REFLECTION-INVERSION
# ----------------------------------------------------------------------
#
# För ett symmetriskt homogent prov:
#
# K = (S11^2 - S21^2 + 1)/(2 S11)
# Gamma_interface = K +/- sqrt(K^2-1)
#
# Vi väljer roten med |Gamma| <= 1.
#
# Därefter:
# T = (S11 + S21 - Gamma) /
#     (1 - (S11 + S21) Gamma)
#
# För vårt frekvensområde och vår korta provlängd blir fasgrenen
# okomplicerad. För högre frekvenser/längre prover behöver fasen
# unwrapas och branch-valet behandlas explicit.

def invert_sparams_to_eps(S11, S21, length_m):
    S11 = np.asarray(S11, dtype=complex)
    S21 = np.asarray(S21, dtype=complex)

    # Undvik numerisk singularitet om S11 blir extremt nära noll.
    tiny = 1e-14
    S11_safe = np.where(np.abs(S11) < tiny, tiny + 0j, S11)

    K = (S11_safe**2 - S21**2 + 1.0) / (2.0 * S11_safe)

    root = np.sqrt(K**2 - 1.0)
    G1 = K + root
    G2 = K - root

    # Fysikalisk passiv rot: normalt |Gamma| <= 1.
    Gamma = np.where(np.abs(G1) <= 1.0, G1, G2)

    T = (
        (S11 + S21 - Gamma)
        / (1.0 - (S11 + S21) * Gamma)
    )

    # gamma L = -ln(T)
    gamma = -np.log(T) / length_m

    # För lossless material gäller gamma = j*k0*sqrt(eps_r).
    # Därför:
    eps_est = (gamma / (1j * k0))**2

    # Säkerställ vår teckenkonvention eps' - j eps''.
    # Om numeriska branch-effekter ger fel tecken väljer vi konjugat.
    eps_est = np.where(np.imag(eps_est) > 0, np.conj(eps_est), eps_est)

    return eps_est


EPS_RECOVERED = invert_sparams_to_eps(S11_TRUE, S21_TRUE, L_NOM)


# ----------------------------------------------------------------------
# STEG 7 – FRÅN eps* TILL MATERIALDÄMPNING
# ----------------------------------------------------------------------

def attenuation_db_per_m_from_eps(eps_complex):
    root_eps = np.sqrt(np.asarray(eps_complex, dtype=complex))
    root_eps = np.where(np.real(root_eps) < 0, -root_eps, root_eps)

    gamma = 1j * k0 * root_eps
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)

    return 8.685889638 * np.real(gamma)


A_REFERENCE = attenuation_db_per_m_from_eps(EPS_TRUE)


# ----------------------------------------------------------------------
# STEG 8 – FINGERADE STANDARDOSÄKERHETER
# ----------------------------------------------------------------------

UNC = {
    # Provlängd
    "length_std_m": 0.05e-3,       # 0.05 mm

    # VNA slumpmässig mätning, applicerad separat på S11 och S21.
    "vna_mag_rel": 0.002,          # 0.2 %
    "vna_phase_deg": 0.20,         # 0.20 grader

    # Kalibrering/referensplan:
    # gemensamt komplex skalfel i respektive S-parameter.
    "cal_mag_rel": 0.001,          # 0.1 %
    "cal_phase_deg": 0.10,         # 0.10 grader

    # Återmontering / kontakt / position.
    "repeat_mag_rel": 0.0015,      # 0.15 %
    "repeat_phase_deg": 0.10,      # 0.10 grader

    # Radialt luftgap vid ytterledaren.
    "gap_mean_m": 20e-6,           # 20 um
    "gap_std_m": 10e-6,            # 10 um
}


# ----------------------------------------------------------------------
# STEG 9 – HJÄLPFUNKTION FÖR KOMPLEXA MÄTFEL
# ----------------------------------------------------------------------

def perturb_complex(z, mag_rel_std, phase_deg_std):
    """
    Multiplikativ magnitud- och fasperturbation.
    """
    mag_factor = rng.normal(1.0, mag_rel_std)
    phase_rad = np.deg2rad(rng.normal(0.0, phase_deg_std))

    return z * mag_factor * np.exp(1j * phase_rad)


# ----------------------------------------------------------------------
# STEG 10 – MONTE CARLO MED VALDA FELKÄLLOR
# ----------------------------------------------------------------------

def run_mc(active_sources):
    out_A = np.empty((N_MC, len(frequencies)))

    for i in range(N_MC):

        # --------------------------------------------------------------
        # A. FYSISK PROVLÄNGD
        # --------------------------------------------------------------

        if "length" in active_sources:
            L_phys = rng.normal(L_NOM, UNC["length_std_m"])
        else:
            L_phys = L_NOM

        # Vid parameterextraktionen antar vi att samma uppmätta längd används.
        # I denna första version låter vi alltså längdosäkerheten representera
        # osäkerheten i den längd som matas in i inversionen.
        L_used = L_phys

        # --------------------------------------------------------------
        # B. RADIALT LUFTGAP
        # --------------------------------------------------------------

        if "radial_gap" in active_sources:
            gap = max(
                rng.normal(
                    UNC["gap_mean_m"],
                    UNC["gap_std_m"]
                ),
                0.0
            )
            eps_physical = effective_eps_with_outer_gap(EPS_TRUE, gap)
        else:
            eps_physical = EPS_TRUE

        # --------------------------------------------------------------
        # C. IDEALA S-PARAMETRAR FÖR DENNA REALISATION
        # --------------------------------------------------------------

        S11_i, S21_i = sparams_from_eps(
            eps_physical,
            L_phys
        )

        # --------------------------------------------------------------
        # D. VNA-MÄTOSÄKERHET
        # --------------------------------------------------------------

        if "VNA_measurement" in active_sources:
            S11_i = np.array([
                perturb_complex(
                    z,
                    UNC["vna_mag_rel"],
                    UNC["vna_phase_deg"]
                )
                for z in S11_i
            ])

            S21_i = np.array([
                perturb_complex(
                    z,
                    UNC["vna_mag_rel"],
                    UNC["vna_phase_deg"]
                )
                for z in S21_i
            ])

        # --------------------------------------------------------------
        # E. KALIBRERING / REFERENSPLAN
        # --------------------------------------------------------------

        if "calibration" in active_sources:
            S11_i = np.array([
                perturb_complex(
                    z,
                    UNC["cal_mag_rel"],
                    UNC["cal_phase_deg"]
                )
                for z in S11_i
            ])

            S21_i = np.array([
                perturb_complex(
                    z,
                    UNC["cal_mag_rel"],
                    UNC["cal_phase_deg"]
                )
                for z in S21_i
            ])

        # --------------------------------------------------------------
        # F. ÅTERMONTERING
        # --------------------------------------------------------------

        if "repeatability" in active_sources:
            S11_i = np.array([
                perturb_complex(
                    z,
                    UNC["repeat_mag_rel"],
                    UNC["repeat_phase_deg"]
                )
                for z in S11_i
            ])

            S21_i = np.array([
                perturb_complex(
                    z,
                    UNC["repeat_mag_rel"],
                    UNC["repeat_phase_deg"]
                )
                for z in S21_i
            ])

        # --------------------------------------------------------------
        # G. INVERTERA S11,S21 -> eps*
        # --------------------------------------------------------------

        eps_est = invert_sparams_to_eps(
            S11_i,
            S21_i,
            L_used
        )

        # --------------------------------------------------------------
        # H. eps* -> dB/m
        # --------------------------------------------------------------

        out_A[i, :] = attenuation_db_per_m_from_eps(
            eps_est
        )

    return out_A


# ----------------------------------------------------------------------
# STEG 11 – FULL MONTE CARLO
# ----------------------------------------------------------------------

sources = [
    "length",
    "VNA_measurement",
    "calibration",
    "repeatability",
    "radial_gap",
]

A_FULL = run_mc(set(sources))

q025, q50, q975 = np.quantile(
    A_FULL,
    [0.025, 0.50, 0.975],
    axis=0
)

var_full = np.var(A_FULL, axis=0, ddof=1)


# ----------------------------------------------------------------------
# STEG 12 – UNCERTAINTY BUDGET: EN FELKÄLLA I TAGET
# ----------------------------------------------------------------------

individual_variances = {}

for source in sources:
    A_i = run_mc({source})
    individual_variances[source] = np.var(
        A_i,
        axis=0,
        ddof=1
    )


rows = []

for j, f in enumerate(frequencies):

    sum_individual = sum(
        individual_variances[s][j]
        for s in sources
    )

    for source in sources:

        v = individual_variances[source][j]

        raw = (
            100.0 * v / var_full[j]
            if var_full[j] > 0 else np.nan
        )

        normalized = (
            100.0 * v / sum_individual
            if sum_individual > 0 else np.nan
        )

        rows.append({
            "frequency_Hz": f,
            "frequency_label": frequency_labels[j],
            "source": source,
            "variance": v,
            "raw_variance_contribution_percent": raw,
            "normalized_budget_percent": normalized,
        })


budget = pd.DataFrame(rows)
budget.to_csv(
    "synthetic_coaxial_uq_budget.csv",
    index=False
)


summary = pd.DataFrame({
    "frequency_Hz": frequencies,
    "frequency_label": frequency_labels,
    "reference_dB_per_m": A_REFERENCE,
    "median_dB_per_m": q50,
    "p2p5_dB_per_m": q025,
    "p97p5_dB_per_m": q975,
    "recovered_eps_real_no_error": np.real(EPS_RECOVERED),
    "recovered_eps_loss_no_error": -np.imag(EPS_RECOVERED),
})

summary.to_csv(
    "synthetic_coaxial_uq_summary.csv",
    index=False
)


# ----------------------------------------------------------------------
# STEG 13 – TERMINALUTSKRIFT
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("SYNTETISK UQ – KOAXIAL TRANSMISSIONS-/REFLEKTIONSFIxtUR")
print("======================================================================")
print()

print(f"Koaxial geometri: a={A_RAD*1e3:.2f} mm, b={B_RAD*1e3:.2f} mm")
print(f"Provlangd: {L_NOM*1e3:.2f} mm")
print(f"Luftfylld referensimpedans: {Z0:.2f} ohm")
print()
print("OBS: alla osakerhetsnivaer ar fingerade.")
print()

print("Kontroll av inversion utan fel:")
for j, label in enumerate(frequency_labels):
    print(
        f"{label:7s}: "
        f"true eps'={np.real(EPS_TRUE[j]):.5f}, "
        f"recovered eps'={np.real(EPS_RECOVERED[j]):.5f}, "
        f"true eps''={-np.imag(EPS_TRUE[j]):.5f}, "
        f"recovered eps''={-np.imag(EPS_RECOVERED[j]):.5f}"
    )

print()

for j, f in enumerate(frequencies):

    print(f"--- {frequency_labels[j]} ---")
    print(f"Referens = {A_REFERENCE[j]:.6f} dB/m")

    print(
        f"Full MC: median={q50[j]:.6f}, "
        f"95%=[{q025[j]:.6f}, {q975[j]:.6f}] dB/m"
    )

    subset = budget[
        budget["frequency_Hz"] == f
    ].copy()

    subset = subset.sort_values(
        "normalized_budget_percent",
        ascending=False
    )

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
# STEG 14 – FIGUR: dB/m + 95 %-INTERVALL
# ----------------------------------------------------------------------

plt.figure(figsize=(8.2, 4.8))

plt.semilogx(
    frequencies,
    A_REFERENCE,
    marker="o",
    label="Referens"
)

plt.semilogx(
    frequencies,
    q50,
    marker="o",
    label="Monte Carlo-median"
)

plt.fill_between(
    frequencies,
    q025,
    q975,
    alpha=0.25,
    label="95 % intervall"
)

plt.xlabel("Frekvens [Hz]")
plt.ylabel("Materialdämpning [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "synthetic_coaxial_uq_attenuation.png",
    dpi=200
)

plt.close()


# ----------------------------------------------------------------------
# STEG 15 – FIGUR: UNCERTAINTY BUDGET
# ----------------------------------------------------------------------

pivot = budget.pivot(
    index="frequency_label",
    columns="source",
    values="normalized_budget_percent"
)

pivot = pivot.reindex(frequency_labels)

ax = pivot.plot(
    kind="bar",
    stacked=True,
    figsize=(9.0, 5.2)
)

ax.set_xlabel("Frekvens")
ax.set_ylabel("Normaliserad uncertainty budget [%]")
ax.set_ylim(0, 100)
ax.legend(
    title="Osäkerhetskälla",
    bbox_to_anchor=(1.02, 1),
    loc="upper left"
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "synthetic_coaxial_uq_budget.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ----------------------------------------------------------------------
# KLART
# ----------------------------------------------------------------------
#
# Resultat:
#
# synthetic_coaxial_uq_summary.csv
# synthetic_coaxial_uq_budget.csv
# synthetic_coaxial_uq_attenuation.png
# synthetic_coaxial_uq_budget.png
#
# Viktiga framtida förbättringar:
# - använd verklig koaxial fixturgeometri,
# - använd verkliga VNA-specifikationer,
# - modellera innerledar-gap och ändeffekter,
# - modellera referensplansfel explicit som elektrisk längd,
# - validera inversionen mot känd referens,
# - utöka frekvensområdet och hantera fasbrancher explicit.
