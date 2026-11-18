"""
coaxial_method_limit_study.py
=============================

METODGRÄNSSTUDIE FÖR KOAXIAL TRANSMISSIONS-/REFLEKTIONSMÄTNING.

Fråga:
Hur lång måste en provsektion vara för att en låg materialdämpning ska
kunna bestämmas med rimlig relativ osäkerhet från S11 och S21?

Vi varierar:
    - frekvens
    - provlängd
    - VNA-osäkerhetsnivå

och beräknar Monte Carlo-osäkerheten i A [dB/m].

Viktiga förbättringar jämfört med första koaxialscriptet:
1. Provlängdsosäkerheten modelleras korrekt:
       L_true är fysisk längd,
       L_used = L_true + mätfel används i inversionen.
2. Fokus ligger på metodens mätbarhetsgräns, inte bara en budget för
   ett enda godtyckligt prov.
3. Vi redovisar även provets totala sanna transmissionsdämpning
       A[dB/m] * L[m]
   så att den kan jämföras med VNA-magnitudosäkerheten.

Alla VNA-osäkerhetsnivåer är fortfarande illustrativa/fingerade.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi
C0 = 1.0 / np.sqrt(EPS0 * MU0)

SEED = 20260908
N_MC = 12000
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------
# STUDERADE FREKVENSER OCH PROVLÄNGDER
# ----------------------------------------------------------------------

frequencies = np.array([1e5, 1e6, 1e7, 1e8], dtype=float)
frequency_labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

lengths_m = np.array([10, 20, 50, 100, 200], dtype=float) * 1e-3

omega = 2*np.pi*frequencies
k0 = omega/C0

# ----------------------------------------------------------------------
# SAMMA SYNTETISKA MATERIAL SOM TIDIGARE
# ----------------------------------------------------------------------

EPS_S = 7.0
EPS_INF = 5.5
TAU = 2.0e-7
SIGMA_DC = 1.0e-4

def material_eps_complex(f_hz):
    f_hz = np.asarray(f_hz, dtype=float)
    w = 2*np.pi*f_hz
    eps_debye = EPS_INF + (EPS_S-EPS_INF)/(1 + 1j*w*TAU)
    return eps_debye - 1j*SIGMA_DC/(w*EPS0)

EPS_TRUE = material_eps_complex(frequencies)

# ----------------------------------------------------------------------
# KOAXIAL GEOMETRI
# ----------------------------------------------------------------------

a = 3.00e-3
b = 6.90e-3

Z0 = (
    (1/(2*np.pi))
    * np.sqrt(MU0/EPS0)
    * np.log(b/a)
)

# ----------------------------------------------------------------------
# FRAMÅTMODELL: eps* -> S11,S21
# ----------------------------------------------------------------------

def sparams_from_eps(eps_complex, length_m):
    root_eps = np.sqrt(np.asarray(eps_complex, dtype=complex))
    root_eps = np.where(np.real(root_eps) < 0, -root_eps, root_eps)

    gamma = 1j*k0*root_eps
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)

    Zc = Z0/root_eps

    A = np.cosh(gamma*length_m)
    B = Zc*np.sinh(gamma*length_m)
    C = np.sinh(gamma*length_m)/Zc
    D = A

    den = A + B/Z0 + C*Z0 + D

    S11 = (A + B/Z0 - C*Z0 - D)/den
    S21 = 2/den

    return S11, S21

# ----------------------------------------------------------------------
# INVERSION: S11,S21 -> eps*
# ----------------------------------------------------------------------

def invert_sparams_to_eps(S11, S21, length_used):
    tiny = 1e-14
    S11_safe = np.where(np.abs(S11) < tiny, tiny+0j, S11)

    K = (S11_safe**2 - S21**2 + 1)/(2*S11_safe)
    root = np.sqrt(K**2 - 1)

    G1 = K + root
    G2 = K - root
    Gamma = np.where(np.abs(G1) <= 1, G1, G2)

    T = (S11 + S21 - Gamma)/(1 - (S11 + S21)*Gamma)

    # Fasbranch:
    # np.angle(T) ligger i [-pi,pi]. Vi använder här den gren som ligger
    # närmast den förväntade elektriska längden för vårt syntetiska fall.
    #
    # För varje frekvens väljer vi heltalsmultipeln 2*pi som ger en
    # faskonstant närmast nominal materialmodell. Detta är rimligt i en
    # metodstudie men måste i verklig analys ersättas av robust phase unwrap.
    mag = np.abs(T)
    phase_wrapped = np.angle(T)

    root_nom = np.sqrt(EPS_TRUE)
    gamma_nom = 1j*k0*root_nom
    expected_phase = -np.imag(gamma_nom)*length_used

    phase_unwrapped = np.empty_like(phase_wrapped)

    for j in range(len(frequencies)):
        n = np.round((expected_phase[j] - phase_wrapped[j])/(2*np.pi))
        phase_unwrapped[j] = phase_wrapped[j] + 2*np.pi*n

    logT = np.log(mag) + 1j*phase_unwrapped
    gamma = -logT/length_used

    eps_est = (gamma/(1j*k0))**2
    eps_est = np.where(np.imag(eps_est) > 0, np.conj(eps_est), eps_est)

    return eps_est

# ----------------------------------------------------------------------
# eps* -> dB/m
# ----------------------------------------------------------------------

def attenuation_from_eps(eps_complex):
    root_eps = np.sqrt(np.asarray(eps_complex, dtype=complex))
    root_eps = np.where(np.real(root_eps) < 0, -root_eps, root_eps)

    gamma = 1j*k0*root_eps
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)

    return 8.685889638*np.real(gamma)

A_TRUE = attenuation_from_eps(EPS_TRUE)

# ----------------------------------------------------------------------
# VNA-SCENARIER
# ----------------------------------------------------------------------
#
# Dessa är INTE specifikationer för ett bestämt instrument.
# De används för att visa hur metodgränsen flyttas när mätkvaliteten ändras.

SCENARIOS = {
    "optimistic": {
        "mag_rel": 0.0002,       # 0.02 %
        "phase_deg": 0.02,
    },
    "intermediate": {
        "mag_rel": 0.0010,       # 0.10 %
        "phase_deg": 0.10,
    },
    "conservative": {
        "mag_rel": 0.0020,       # 0.20 %
        "phase_deg": 0.20,
    },
}

# Provlängdens standardosäkerhet.
LENGTH_STD_M = 0.05e-3  # 0.05 mm

def perturb(z, mag_rel, phase_deg):
    mag_factor = rng.normal(1.0, mag_rel)
    phase = np.deg2rad(rng.normal(0.0, phase_deg))
    return z*mag_factor*np.exp(1j*phase)

# ----------------------------------------------------------------------
# MONTE CARLO FÖR EN LÄNGD OCH ETT VNA-SCENARIO
# ----------------------------------------------------------------------

def run_case(L_true, scenario):
    S11_true, S21_true = sparams_from_eps(EPS_TRUE, L_true)

    out = np.empty((N_MC, len(frequencies)))

    for i in range(N_MC):
        # FYSISK längd är L_true.
        # Den längd vi matar in i inversionen är uppmätt med fel.
        L_used = rng.normal(L_true, LENGTH_STD_M)
        L_used = max(L_used, 1e-6)

        S11 = np.array([
            perturb(z, scenario["mag_rel"], scenario["phase_deg"])
            for z in S11_true
        ])

        S21 = np.array([
            perturb(z, scenario["mag_rel"], scenario["phase_deg"])
            for z in S21_true
        ])

        eps_est = invert_sparams_to_eps(S11, S21, L_used)
        out[i, :] = attenuation_from_eps(eps_est)

    return out

# ----------------------------------------------------------------------
# KÖR HELA STUDIEN
# ----------------------------------------------------------------------

rows = []

for scenario_name, scenario in SCENARIOS.items():

    for L in lengths_m:

        A_mc = run_case(L, scenario)

        q025, q50, q975 = np.quantile(
            A_mc, [0.025, 0.50, 0.975], axis=0
        )

        for j, f in enumerate(frequencies):

            # Relativ 95 %-halvbredd runt medianen.
            half_width = 0.5*(q975[j]-q025[j])

            relative_half_width_pct = (
                100*half_width/A_TRUE[j]
            )

            # Bias relativt det sanna värdet.
            bias_pct = (
                100*(q50[j]-A_TRUE[j])/A_TRUE[j]
            )

            # Sann total materialdämpning genom provet.
            insertion_loss_material_db = A_TRUE[j]*L

            # Ungefärlig 1-sigma magnitudnivå uttryckt i dB.
            vna_mag_sigma_db = 20*np.log10(1 + scenario["mag_rel"])

            rows.append({
                "scenario": scenario_name,
                "frequency_Hz": f,
                "frequency_label": frequency_labels[j],
                "length_mm": L*1e3,
                "true_attenuation_dB_per_m": A_TRUE[j],
                "true_material_loss_through_sample_dB": insertion_loss_material_db,
                "VNA_mag_sigma_approx_dB": vna_mag_sigma_db,
                "median_dB_per_m": q50[j],
                "p2p5_dB_per_m": q025[j],
                "p97p5_dB_per_m": q975[j],
                "relative_95_half_width_percent": relative_half_width_pct,
                "bias_percent": bias_pct,
            })

df = pd.DataFrame(rows)
df.to_csv("coaxial_method_limit_study.csv", index=False)

# ----------------------------------------------------------------------
# TERMINAL: KOMPAKT TABELL
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("KOAXIAL METODGRÄNSSTUDIE")
print("======================================================================")
print()
print(f"Referenskoax: Z0 = {Z0:.2f} ohm")
print(f"Length measurement std = {LENGTH_STD_M*1e3:.3f} mm")
print()
print("Sann dämpning [dB/m]:")
for j, label in enumerate(frequency_labels):
    print(f"  {label:7s}: {A_TRUE[j]:.6f}")
print()

for scenario_name in SCENARIOS:

    print("----------------------------------------------------------------------")
    print(f"VNA-scenario: {scenario_name}")
    print("----------------------------------------------------------------------")

    sub_s = df[df["scenario"] == scenario_name]

    for label in frequency_labels:

        sub = sub_s[sub_s["frequency_label"] == label]

        print()
        print(f"{label}:")
        for _, r in sub.iterrows():
            print(
                f"  L={r['length_mm']:6.0f} mm | "
                f"sample loss={r['true_material_loss_through_sample_dB']:.5f} dB | "
                f"95%-halvbredd={r['relative_95_half_width_percent']:8.1f}% | "
                f"bias={r['bias_percent']:8.1f}%"
            )

    print()

# ----------------------------------------------------------------------
# FIGUR 1 – RELATIV UQ MOT PROVLÄNGD, EN KURVA PER FREKVENS
#            INTERMEDIATE VNA-SCENARIO
# ----------------------------------------------------------------------

plot_df = df[df["scenario"] == "intermediate"]

plt.figure(figsize=(8.3, 5.0))

for label in frequency_labels:
    sub = plot_df[plot_df["frequency_label"] == label]
    plt.loglog(
        sub["length_mm"],
        sub["relative_95_half_width_percent"],
        marker="o",
        label=label
    )

for target in [10, 20, 50, 100]:
    plt.axhline(target, linestyle=":", linewidth=0.9)

plt.xlabel("Provlängd [mm]")
plt.ylabel("Relativ 95 %-halvbredd i dB/m [%]")
plt.grid(True, which="both", alpha=0.3)
plt.legend(title="Frekvens")
plt.tight_layout()
plt.savefig(
    "coaxial_method_limit_vs_length.pdf",
    bbox_inches="tight"
)
plt.savefig(
    "coaxial_method_limit_vs_length.png",
    dpi=220,
    bbox_inches="tight"
)
plt.close()

# ----------------------------------------------------------------------
# FIGUR 2 – JÄMFÖR VNA-SCENARIER VID 100 MHz
# ----------------------------------------------------------------------

plt.figure(figsize=(8.3, 5.0))

for scenario_name in SCENARIOS:
    sub = df[
        (df["scenario"] == scenario_name)
        & (df["frequency_label"] == "100 MHz")
    ]

    plt.loglog(
        sub["length_mm"],
        sub["relative_95_half_width_percent"],
        marker="o",
        label=scenario_name
    )

for target in [10, 20, 50, 100]:
    plt.axhline(target, linestyle=":", linewidth=0.9)

plt.xlabel("Provlängd [mm]")
plt.ylabel("Relativ 95 %-halvbredd i dB/m [%]")
plt.grid(True, which="both", alpha=0.3)
plt.legend(title="VNA-scenario")
plt.tight_layout()
plt.savefig(
    "coaxial_method_limit_vna_scenarios_100MHz.pdf",
    bbox_inches="tight"
)
plt.savefig(
    "coaxial_method_limit_vna_scenarios_100MHz.png",
    dpi=220,
    bbox_inches="tight"
)
plt.close()

print("Skapade filer:")
print("  coaxial_method_limit_study.csv")
print("  coaxial_method_limit_vs_length.pdf")
print("  coaxial_method_limit_vna_scenarios_100MHz.pdf")
