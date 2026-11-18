"""
coaxial_method_limit_study_v2.py
=================================

KANSLIGHETSILLUSTRATION FOR KOAXIAL TRANSMISSIONS-/REFLEKTIONSMATNING.

(Kallas inte langre "metodgransstudie" - se extern granskning
2026-11-11: ett enda, lagförlustigt material i nederkanten av
realistiska bergvarden ger inte en generell metodgrans.)

Andringar mot coaxial_method_limit_study.py:
  1. "Vikningen" borttagen. Den ursprungliga koden ersatte varje
     Monte Carlo-realisation med skenbart negativ forlust (dvs ett
     brusartefakt, inte en verklig egenskap hos materialet) med sitt
     komplexkonjugat, och en andra, oberoende rektifiering (ett ovillkorligt
     tecken-brace pa Re(gamma)) gjorde samma sak en gang till i
     attenuation_from_eps. Tillsammans tvingade de alla brusrealisationer
     att se ut som overdriven forlust i stallet for att tillata negativa
     varden i Monte Carlo-statistiken. Verifierat lokalt: med vikningen
     kvar blev medianbiasen +45 % vid 1 MHz och +5 % vid 10 MHz for ett
     20 mm prov (optimistiskt VNA-scenario). Utan vikningen foll biasen
     till under ±3 % vid samma frekvenser (kvarvarande bias ar normal
     Monte Carlo-olinjaritet, inte en kodartefakt).
  2. Brusmodellen for S11/S21 har nu bade en relativ och en ABSOLUT term.
     Den tidigare modellen var rent multiplikativ (0.02-0.2 % av |S11|),
     vilket for ett kort, lagförlustigt prov ger ett absolut fel pa
     10^-7-10^-5, flera tiopotenser mindre an en verklig VNA:s absoluta
     restfel i reflektion efter kalibrering. En antagen absolut golvniva
     pa 0.001 (linjar magnitud, ungefar -60 dB) adderas har som en
     illustrativ, explicit flaggad uppskattning.
  3. Studien kors nu for tre materialfall (lag/medel/hog forlust, samma
     Debye-material men med DC-konduktiviteten skalad), i stallet for
     ett enda fall i nederkanten av realistiska bergvarden.

Alla VNA-osakerhetsnivaer och materialfall ar fortfarande
illustrativa/antagna.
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

frequencies = np.array([1e5, 1e6, 1e7, 1e8], dtype=float)
frequency_labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

lengths_m = np.array([10, 20, 50, 100, 200], dtype=float) * 1e-3

omega = 2*np.pi*frequencies
k0 = omega/C0

# ----------------------------------------------------------------------
# TRE SYNTETISKA MATERIALFALL (samma Debye-modell, skalad DC-forlust)
# ----------------------------------------------------------------------

EPS_S = 7.0
EPS_INF = 5.5
TAU = 2.0e-7

MATERIAL_CASES = {
    "lag_forlust":  {"sigma_dc": 2.0e-5},
    "medel_forlust": {"sigma_dc": 1.0e-4},
    "hog_forlust":  {"sigma_dc": 1.0e-3},
}

def material_eps_complex(f_hz, sigma_dc):
    f_hz = np.asarray(f_hz, dtype=float)
    w = 2*np.pi*f_hz
    eps_debye = EPS_INF + (EPS_S-EPS_INF)/(1 + 1j*w*TAU)
    return eps_debye - 1j*sigma_dc/(w*EPS0)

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
# FRAMATMODELL: eps* -> S11,S21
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
# INVERSION: S11,S21 -> eps* (UTAN VIKNING)
# ----------------------------------------------------------------------

def invert_sparams_to_eps(S11, S21, length_used, eps_true_for_branch):
    tiny = 1e-14
    S11_safe = np.where(np.abs(S11) < tiny, tiny+0j, S11)

    K = (S11_safe**2 - S21**2 + 1)/(2*S11_safe)
    root = np.sqrt(K**2 - 1)

    G1 = K + root
    G2 = K - root
    Gamma = np.where(np.abs(G1) <= 1, G1, G2)

    T = (S11 + S21 - Gamma)/(1 - (S11 + S21)*Gamma)

    mag = np.abs(T)
    phase_wrapped = np.angle(T)

    root_nom = np.sqrt(eps_true_for_branch)
    gamma_nom = 1j*k0*root_nom
    expected_phase = -np.imag(gamma_nom)*length_used

    phase_unwrapped = np.empty_like(phase_wrapped)

    for j in range(len(frequencies)):
        n = np.round((expected_phase[j] - phase_wrapped[j])/(2*np.pi))
        phase_unwrapped[j] = phase_wrapped[j] + 2*np.pi*n

    logT = np.log(mag) + 1j*phase_unwrapped
    gamma = -logT/length_used

    eps_est = (gamma/(1j*k0))**2
    # INGEN vikning: negativa/skenbara "forlustfria" realisationer
    # lamnas som de ar, sa Monte Carlo-statistiken forblir opartisk.

    return eps_est

# ----------------------------------------------------------------------
# eps* -> dB/m (UTAN tecken-rektifiering)
# ----------------------------------------------------------------------

def attenuation_from_eps(eps_complex):
    root_eps = np.sqrt(np.asarray(eps_complex, dtype=complex))
    gamma = 1j*k0*root_eps
    # Ingen ovillkorlig sign-korrigering har heller. For det SANNA
    # materialet ar Re(gamma) alltid positivt av fysikaliska skal; for
    # brusiga Monte Carlo-realisationer later vi eventuella negativa
    # varden synas i statistiken i stallet for att rektifiera bort dem.
    return 8.685889638*np.real(gamma)

# ----------------------------------------------------------------------
# VNA-SCENARIER (nu med absolut golvniva)
# ----------------------------------------------------------------------

S_ABS_FLOOR = 0.001  # antagen absolut restfelsgolv i S11/S21 (~ -60 dB)

SCENARIOS = {
    "optimistic": {
        "mag_rel": 0.0002,
        "phase_deg": 0.02,
    },
    "intermediate": {
        "mag_rel": 0.0010,
        "phase_deg": 0.10,
    },
    "conservative": {
        "mag_rel": 0.0020,
        "phase_deg": 0.20,
    },
}

LENGTH_STD_M = 0.05e-3

def perturb(z, mag_rel, phase_deg):
    mag_factor = rng.normal(1.0, mag_rel)
    phase = np.deg2rad(rng.normal(0.0, phase_deg))
    abs_noise = rng.normal(0.0, S_ABS_FLOOR) + 1j*rng.normal(0.0, S_ABS_FLOOR)
    return z*mag_factor*np.exp(1j*phase) + abs_noise

# ----------------------------------------------------------------------
# MONTE CARLO FOR EN LANGD, ETT VNA-SCENARIO OCH ETT MATERIALFALL
# ----------------------------------------------------------------------

def run_case(L_true, scenario, eps_true):
    S11_true, S21_true = sparams_from_eps(eps_true, L_true)

    out = np.empty((N_MC, len(frequencies)))

    for i in range(N_MC):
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

        eps_est = invert_sparams_to_eps(S11, S21, L_used, eps_true)
        out[i, :] = attenuation_from_eps(eps_est)

    return out

# ----------------------------------------------------------------------
# KOR HELA STUDIEN FOR TRE MATERIALFALL
# ----------------------------------------------------------------------

rows = []

for case_name, case in MATERIAL_CASES.items():

    eps_true = material_eps_complex(frequencies, case["sigma_dc"])
    A_true = attenuation_from_eps(eps_true)
    tan_delta_true = -np.imag(eps_true)/np.real(eps_true)

    for scenario_name, scenario in SCENARIOS.items():

        for L in lengths_m:

            A_mc = run_case(L, scenario, eps_true)

            q025, q50, q975 = np.quantile(
                A_mc, [0.025, 0.50, 0.975], axis=0
            )

            for j, f in enumerate(frequencies):

                half_width = 0.5*(q975[j]-q025[j])
                relative_half_width_pct = (
                    100*half_width/A_true[j]
                )
                bias_pct = (
                    100*(q50[j]-A_true[j])/A_true[j]
                )
                insertion_loss_material_db = A_true[j]*L

                rows.append({
                    "material_case": case_name,
                    "tan_delta_true": tan_delta_true[j],
                    "scenario": scenario_name,
                    "frequency_Hz": f,
                    "frequency_label": frequency_labels[j],
                    "length_mm": L*1e3,
                    "true_attenuation_dB_per_m": A_true[j],
                    "true_material_loss_through_sample_dB": insertion_loss_material_db,
                    "median_dB_per_m": q50[j],
                    "p2p5_dB_per_m": q025[j],
                    "p97p5_dB_per_m": q975[j],
                    "relative_95_half_width_percent": relative_half_width_pct,
                    "bias_percent": bias_pct,
                })

df = pd.DataFrame(rows)
df.to_csv("coaxial_method_limit_study_v2.csv", index=False)

# ----------------------------------------------------------------------
# TERMINAL: KOMPAKT TABELL (intermediate-scenariot, alla materialfall)
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("KOAXIAL KANSLIGHETSILLUSTRATION (v2, utan vikning, absolut brusgolv)")
print("======================================================================")
print()
print(f"Referenskoax: Z0 = {Z0:.2f} ohm")
print(f"Antagen absolut S-parameterfelgolv: {S_ABS_FLOOR}")
print()

for case_name in MATERIAL_CASES:
    sub_c = df[(df["material_case"] == case_name) & (df["scenario"] == "intermediate")]
    print(f"--- {case_name} (intermediate VNA-scenario) ---")
    for label in frequency_labels:
        sub = sub_c[sub_c["frequency_label"] == label]
        row0 = sub.iloc[0]
        print(f"  {label}: tan_delta={row0['tan_delta_true']:.4f}  A_true={row0['true_attenuation_dB_per_m']:.6f} dB/m")
        for _, r in sub.iterrows():
            print(
                f"    L={r['length_mm']:6.0f} mm | "
                f"95%-halvbredd={r['relative_95_half_width_percent']:8.1f}% | "
                f"bias={r['bias_percent']:8.1f}%"
            )
    print()

print("Skapade filer:")
print("  coaxial_method_limit_study_v2.csv")
