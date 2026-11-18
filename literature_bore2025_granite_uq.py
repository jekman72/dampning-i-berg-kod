"""
literature_bore2025_granite_uq.py
=================================

LITTERATURBASERAT UQ-EXEMPEL MED VERKLIGA PUBLICERADE GRANITDATA.

Källa
-----
T. Bore et al.,
"Coaxial method to investigate broadband dielectric properties of rocks
over the 5 Hz to 3 GHz frequency range",
Journal of Rock Mechanics and Geotechnical Engineering,
17(11), 6837–6852, 2025.
DOI: 10.1016/j.jrmge.2025.04.024

VIKTIG DISTINKTION
------------------
Det här scriptet innehåller två olika saker:

A. PUBLICERADE MATERIALDATA
   CPCM-fitparametrarna för två granitprover, GR-F01 och GR-F02,
   vid nästan identisk volumetrisk vattenhalt:
       F01: theta = 3.56 %
       F02: theta = 3.57 %

   Dessa parametrar kommer från Bore et al., Table 3.

B. ILLUSTRATIV UQ-TOLKNING
   Bore et al. redovisar i Table 2 den genomsnittliga relativa skillnaden
   mellan GP/impedans- och VNA-resultat i det överlappande frekvensområdet.

   För dessa två granitfall är rapporterade genomsnittliga relativa fel:

       GR-F01, theta=3.56 %:
           eps'  : 4.44 %
           eps'' : 11.67 %

       GR-F02, theta=3.57 %:
           eps'  : 4.47 %
           eps'' : 13.44 %

   Dessa tal är INTE rapporterade standardosäkerheter.

   I detta script använder vi dem därför endast i ett tydligt märkt
   "method-discrepancy scenario". Vi antar, enbart för att illustrera
   propagation till dB/m, att de kan användas som relativa 1-sigma-
   spridningar för eps' respektive eps''.

   RESULTATET FÅR DÄRFÖR INTE KALLAS EN FORMELL EXPERIMENTELL UQ
   FÖR BORE ET AL:S MÄTNINGAR.

Syftet är istället:
1. använda riktiga, publicerade materialparametrar,
2. beräkna deras implikation för dB/m i vårt 100 kHz–100 MHz-område,
3. studera mellanprovsvariation F01 kontra F02,
4. demonstrera hur rapporterad metodskillnad kan propageras till dB/m,
5. skapa en mall som senare ersätts med vår egen riktiga uncertainty budget.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# FYSIKALISKA KONSTANTER
# ----------------------------------------------------------------------

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7 * np.pi

SEED = 20260905
N_MC = 20000

rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
# STEG 1 – PUBLICERADE CPCM-PARAMETRAR FRÅN BORE ET AL., TABLE 3
# ----------------------------------------------------------------------
#
# CPCM i Bore et al. består här av:
#
# P1: epsilon-Debye relaxation
# P2: epsilon-Cole-Cole relaxation
# P3: sigma-Cole-Cole relaxation
# samt en apparent DC conductivity sigma0.
#
# Tabellen använder:
#   tau_P1 i ps
#   tau_P2 i microsekunder
#   tau_P3 i ms
#   sigma0 i microS/m
#
# F01 och F02 nedan har praktiskt taget samma volumetriska vattenhalt.

GRANITES = {
    "GR-F01": {
        "theta_percent": 3.56,
        "eps_inf": 5.4,

        # P1: epsilon-Debye
        "delta_eps_P1": 0.6,
        "tau_P1_ps": 3.6,

        # P2: epsilon-Cole-Cole
        "delta_eps_P2": 73.8,
        "tau_P2_us": 0.3,
        "p2_exponent": 0.59,   # 1-alpha in Bore Table 3

        # P3: sigma-Cole-Cole
        "m_P3": 0.8,
        "tau_P3_ms": 5.13,
        "c_P3": 0.49,

        # apparent DC conductivity
        "sigma0_uS_per_m": 138.0,

        # Fit diagnostics from Table 3
        "RMS_percent": 5.6,
        "chi2": 0.13,

        # Table 2: average relative difference/error between
        # GP and VNA in overlapping frequency range.
        "method_rel_eps_real_percent": 4.44,
        "method_rel_eps_imag_percent": 11.67,
    },

    "GR-F02": {
        "theta_percent": 3.57,
        "eps_inf": 5.3,

        # P1: epsilon-Debye
        "delta_eps_P1": 0.7,
        "tau_P1_ps": 3.9,

        # P2: epsilon-Cole-Cole
        "delta_eps_P2": 97.6,
        "tau_P2_us": 0.4,
        "p2_exponent": 0.61,

        # P3: sigma-Cole-Cole
        "m_P3": 0.8,
        "tau_P3_ms": 0.94,
        "c_P3": 0.51,

        "sigma0_uS_per_m": 59.6,

        "RMS_percent": 6.8,
        "chi2": 0.21,

        "method_rel_eps_real_percent": 4.47,
        "method_rel_eps_imag_percent": 13.44,
    },
}


# ----------------------------------------------------------------------
# STEG 2 – FREKVENSVEKTOR
# ----------------------------------------------------------------------

f = np.logspace(5, 8, 181)   # 100 kHz ... 100 MHz
omega = 2.0 * np.pi * f


# ----------------------------------------------------------------------
# STEG 3 – IMPLEMENTERA CPCM ENLIG BORE ET AL., EQ. (23)
# ----------------------------------------------------------------------

def cpcm_eps_r(f_hz, p):
    """
    Returnera komplex effektiv relativ permittivitet enligt CPCM.

    Bore et al. Eq. (23), för deras treprocess-fit:

    eps_eff* =
        eps_inf
        + P1 (epsilon-Debye)
        + P2 (epsilon-Cole-Cole)
        + conductivity term containing P3 and sigma0

    Teckenkonvention:
        eps_r* = eps_r' - j eps_r''
    """

    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)

    tau1 = p["tau_P1_ps"] * 1e-12
    tau2 = p["tau_P2_us"] * 1e-6
    tau3 = p["tau_P3_ms"] * 1e-3

    sigma0 = p["sigma0_uS_per_m"] * 1e-6

    # P1: enkel Debye-relaxation.
    P1 = (
        p["delta_eps_P1"]
        / (1.0 + 1j * w * tau1)
    )

    # P2: Cole-Cole-permittivitetsrelaxation.
    P2 = (
        p["delta_eps_P2"]
        / (
            1.0
            + (1j * w * tau2) ** p["p2_exponent"]
        )
    )

    # P3: frekvensberoende conductivity-relaxation.
    #
    # Bore Eq. (23):
    # -j*sigma0/(w*eps0) *
    # [1 + m/(1-m) * (1 - 1/(1+(j*w*tau)^c))]
    m = p["m_P3"]

    P3_bracket = (
        1.0
        + (m / (1.0 - m))
        * (
            1.0
            - 1.0
            / (
                1.0
                + (1j * w * tau3) ** p["c_P3"]
            )
        )
    )

    conductivity_term = (
        -1j
        * sigma0
        / (w * EPS0)
        * P3_bracket
    )

    return (
        p["eps_inf"]
        + P1
        + P2
        + conductivity_term
    )


# ----------------------------------------------------------------------
# STEG 4 – FRÅN KOMPLEX PERMITTIVITET TILL dB/m
# ----------------------------------------------------------------------

def attenuation_from_complex_eps(f_hz, eps_r_complex, mu_r=1.0):
    """
    CPCM-permittiviteten innehåller redan både dielektrisk och
    konduktiv förlust.

    Därför lägger vi INTE till sigma en gång till.

    gamma = j*omega*sqrt(mu*epsilon*)

    För vald teckenkonvention blir:
        alpha = Re(gamma)
    """

    f_hz = np.asarray(f_hz, dtype=float)
    eps_r_complex = np.asarray(eps_r_complex, dtype=complex)

    w = 2.0 * np.pi * f_hz
    mu = MU0 * mu_r
    eps_complex = EPS0 * eps_r_complex

    gamma = 1j * w * np.sqrt(mu * eps_complex)

    # Välj fysisk gren med positiv dämpning.
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)

    alpha = np.real(gamma)

    return 8.685889638 * alpha


# ----------------------------------------------------------------------
# STEG 5 – BERÄKNA NOMINELLA PUBLICERADE KURVOR
# ----------------------------------------------------------------------

published = {}

for name, p in GRANITES.items():

    eps_complex = cpcm_eps_r(f, p)

    attenuation = attenuation_from_complex_eps(
        f,
        eps_complex,
        mu_r=1.0
    )

    published[name] = {
        "eps_complex": eps_complex,
        "attenuation": attenuation,
    }


# ----------------------------------------------------------------------
# STEG 6 – MELLANPROVSSPRIDNING F01 KONTRA F02
# ----------------------------------------------------------------------
#
# F01 och F02 har nästan identisk vattenhalt men ger inte identiska
# CPCM-parametrar.
#
# Vi använder därför skillnaden mellan deras dB/m-kurvor som ett
# empiriskt mått på mellanprovsvariationen i just denna publicerade studie.
#
# OBS:
# n=2 är alldeles för litet för en formell statistisk materialspridning.
# Detta är därför ett jämförelseintervall, inte ett 95 %-intervall.

A_F01 = published["GR-F01"]["attenuation"]
A_F02 = published["GR-F02"]["attenuation"]

A_mid = 0.5 * (A_F01 + A_F02)
A_low_specimen = np.minimum(A_F01, A_F02)
A_high_specimen = np.maximum(A_F01, A_F02)

relative_half_difference_percent = (
    100.0
    * 0.5
    * np.abs(A_F01 - A_F02)
    / A_mid
)


# ----------------------------------------------------------------------
# STEG 7 – ILLUSTRATIVT "METHOD-DISCREPANCY UQ"-SCENARIO
# ----------------------------------------------------------------------
#
# Bore Table 2 redovisar genomsnittliga relativa skillnader/fel mellan
# GP och VNA för eps' och eps'' i överlappande frekvensområde.
#
# Dessa är INTE standardosäkerheter.
#
# För att demonstrera propagation gör vi ändå ett separat scenario där:
#
#   reported relative error -> antagen 1-sigma relativ spridning
#
# Detta är alltså ett ANALYSANTAGANDE FRÅN OSS, inte ett resultat i artikeln.

uq_scenarios = {}

for name, p in GRANITES.items():

    eps_nom = published[name]["eps_complex"]

    eps_real_nom = np.real(eps_nom)
    eps_imag_loss_nom = -np.imag(eps_nom)

    u_rel_real = p["method_rel_eps_real_percent"] / 100.0
    u_rel_imag = p["method_rel_eps_imag_percent"] / 100.0

    A_mc = np.empty((N_MC, len(f)), dtype=float)

    for i in range(N_MC):

        # Ett gemensamt multiplicativt skalningsfel över frekvens i varje
        # realisation. Detta representerar här metodskillnad, inte vitt brus.
        scale_real = rng.normal(1.0, u_rel_real)
        scale_imag = rng.normal(1.0, u_rel_imag)

        # Säkerställ positiva fysikaliska magnituder.
        scale_real = max(scale_real, 1e-6)
        scale_imag = max(scale_imag, 1e-6)

        eps_real_i = eps_real_nom * scale_real
        eps_loss_i = eps_imag_loss_nom * scale_imag

        eps_i = eps_real_i - 1j * eps_loss_i

        A_mc[i, :] = attenuation_from_complex_eps(
            f,
            eps_i,
            mu_r=1.0
        )

    q025, q50, q975 = np.quantile(
        A_mc,
        [0.025, 0.50, 0.975],
        axis=0
    )

    uq_scenarios[name] = {
        "q025": q025,
        "median": q50,
        "q975": q975,
    }


# ----------------------------------------------------------------------
# STEG 8 – SPARA FREKVENSKURVOR
# ----------------------------------------------------------------------

df = pd.DataFrame({
    "frequency_Hz": f,

    "F01_eps_real": np.real(published["GR-F01"]["eps_complex"]),
    "F01_eps_imag_loss": -np.imag(published["GR-F01"]["eps_complex"]),
    "F01_attenuation_dB_per_m": A_F01,
    "F01_scenario_p2p5_dB_per_m": uq_scenarios["GR-F01"]["q025"],
    "F01_scenario_median_dB_per_m": uq_scenarios["GR-F01"]["median"],
    "F01_scenario_p97p5_dB_per_m": uq_scenarios["GR-F01"]["q975"],

    "F02_eps_real": np.real(published["GR-F02"]["eps_complex"]),
    "F02_eps_imag_loss": -np.imag(published["GR-F02"]["eps_complex"]),
    "F02_attenuation_dB_per_m": A_F02,
    "F02_scenario_p2p5_dB_per_m": uq_scenarios["GR-F02"]["q025"],
    "F02_scenario_median_dB_per_m": uq_scenarios["GR-F02"]["median"],
    "F02_scenario_p97p5_dB_per_m": uq_scenarios["GR-F02"]["q975"],

    "specimen_midpoint_dB_per_m": A_mid,
    "specimen_low_dB_per_m": A_low_specimen,
    "specimen_high_dB_per_m": A_high_specimen,
    "specimen_relative_half_difference_percent": relative_half_difference_percent,
})

df.to_csv(
    "bore2025_granite_literature_uq.csv",
    index=False
)


# ----------------------------------------------------------------------
# STEG 9 – TERMINALRESULTAT VID FYRA FREKVENSER
# ----------------------------------------------------------------------

check_freqs = [1e5, 1e6, 1e7, 1e8]

print()
print("======================================================================")
print("BORE ET AL. 2025 – LITTERATURBASERAT GRANITEXEMPEL")
print("======================================================================")
print()
print("GR-F01 theta = 3.56 %, GR-F02 theta = 3.57 %")
print()
print("OBS: scenariointervallen nedan är vår illustrativa propagation av")
print("rapporterad GP/VNA-metodskillnad, INTE publicerade 95 %-osäkerheter.")
print()

for f0 in check_freqs:

    j = int(np.argmin(np.abs(f - f0)))

    print(f"--- {f[j]/1e6:.3g} MHz ---")

    for name in ["GR-F01", "GR-F02"]:

        A = published[name]["attenuation"][j]
        lo = uq_scenarios[name]["q025"][j]
        med = uq_scenarios[name]["median"][j]
        hi = uq_scenarios[name]["q975"][j]

        eps_c = published[name]["eps_complex"][j]

        print(
            f"{name}: eps'={np.real(eps_c):.4f}, "
            f"eps''={-np.imag(eps_c):.4f}, "
            f"A={A:.4f} dB/m, "
            f"scenario 95%=[{lo:.4f}, {hi:.4f}]"
        )

    print(
        "F01/F02 empirical half-difference in A = "
        f"{relative_half_difference_percent[j]:.2f}%"
    )

    print()


# ----------------------------------------------------------------------
# STEG 10 – FIGUR: PUBLICERADE FITS -> dB/m
# ----------------------------------------------------------------------

plt.figure(figsize=(8.2, 4.9))

plt.loglog(
    f,
    A_F01,
    label="GR-F01, θ=3,56 %"
)

plt.loglog(
    f,
    A_F02,
    label="GR-F02, θ=3,57 %"
)

plt.fill_between(
    f,
    A_low_specimen,
    A_high_specimen,
    alpha=0.20,
    label="Spann mellan GR-F01 och GR-F02"
)

plt.xlabel("Frekvens [Hz]")
plt.ylabel("Beräknad materialdämpning [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "bore2025_granite_attenuation.png",
    dpi=200
)

plt.close()


# ----------------------------------------------------------------------
# STEG 11 – FIGUR: ILLUSTRATIV METHOD-DISCREPANCY PROPAGATION, F01
# ----------------------------------------------------------------------

plt.figure(figsize=(8.2, 4.9))

plt.semilogx(
    f,
    A_F01,
    label="Published CPCM fit -> dB/m"
)

plt.fill_between(
    f,
    uq_scenarios["GR-F01"]["q025"],
    uq_scenarios["GR-F01"]["q975"],
    alpha=0.25,
    label="Illustrative GP/VNA-discrepancy scenario"
)

plt.xlabel("Frequency [Hz]")
plt.ylabel("Calculated material attenuation [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "bore2025_F01_method_discrepancy_scenario.png",
    dpi=200
)

plt.close()


# ----------------------------------------------------------------------
# KLART
# ----------------------------------------------------------------------
#
# Skapade filer:
#
# bore2025_granite_literature_uq.csv
# bore2025_granite_attenuation.png
# bore2025_F01_method_discrepancy_scenario.png
#
# Rapporttolkning:
#
# 1. CPCM-kurvorna bygger på publicerade fitparametrar.
# 2. Skillnaden F01/F02 är verklig mellanprovsskillnad i artikeln,
#    men endast två prover -> inte en formell statistisk UQ.
# 3. "Scenario 95%" bygger på VÅRT antagande att Table 2:s genomsnittliga
#    GP/VNA-relativa fel kan användas som 1-sigma-indikatorer.
# 4. Den delen ska därför kallas scenario-/känslighetsanalys,
#    inte publicerad mätosäkerhet.
