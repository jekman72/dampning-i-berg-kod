"""
synthetic_sensitivity_analysis.py

En enkel one-at-a-time (OAT) känslighetsanalys för det syntetiska UQ-exemplet.

Frågan är:
Vilken parameter påverkar den beräknade dämpningen i dB/m mest?

Parametrar:
    eps_s
    eps_inf
    tau_s
    sigma_dc

Alla materialvärden och variationer är syntetiska.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from attenuation_model import debye_eps_r, attenuation_db_per_m


# ----------------------------------------------------------------------
# STEG 1 – NOMINELLA SYNTETISKA MATERIALPARAMETRAR
# ----------------------------------------------------------------------

NOMINAL = {
    "eps_s": 7.0,
    "eps_inf": 5.5,
    "tau_s": 2.0e-7,
    "sigma_dc": 1.0e-4,
    "mu_r": 1.0,
}


# ----------------------------------------------------------------------
# STEG 2 – RELATIV VARIATION FÖR VARJE PARAMETER
# ----------------------------------------------------------------------
#
# Samma ungefärliga variationer som i Monte Carlo-exemplet.
# OBS: eftersom variationerna är olika stora behöver vi även beräkna
# en normaliserad känslighet.

REL_CHANGE = {
    "eps_s": 0.05,       # +/- 5 %
    "eps_inf": 0.05,     # +/- 5 %
    "tau_s": 0.20,       # +/- 20 %
    "sigma_dc": 0.25,    # +/- 25 %
}


# ----------------------------------------------------------------------
# STEG 3 – FREKVENSER SOM SKA JÄMFÖRAS
# ----------------------------------------------------------------------

frequencies = np.array([1e5, 1e6, 1e7, 1e8], dtype=float)


# ----------------------------------------------------------------------
# STEG 4 – FUNKTION FÖR ATT BERÄKNA DÄMPNING
# ----------------------------------------------------------------------

def calculate_attenuation(params):
    """
    Debye-parametrar -> eps_r*(f) -> gamma -> dB/m.
    """

    eps_r = debye_eps_r(
        frequencies,
        params["eps_s"],
        params["eps_inf"],
        params["tau_s"],
    )

    return attenuation_db_per_m(
        frequencies,
        eps_r,
        params["sigma_dc"],
        params["mu_r"],
    )


# ----------------------------------------------------------------------
# STEG 5 – NOMINELL DÄMPNING
# ----------------------------------------------------------------------

A_nom = calculate_attenuation(NOMINAL)


# ----------------------------------------------------------------------
# STEG 6 – VARIERA EN PARAMETER I TAGET
# ----------------------------------------------------------------------

rows = []

for parameter, rel_change in REL_CHANGE.items():

    params_low = NOMINAL.copy()
    params_high = NOMINAL.copy()

    params_low[parameter] = NOMINAL[parameter] * (1.0 - rel_change)
    params_high[parameter] = NOMINAL[parameter] * (1.0 + rel_change)

    A_low = calculate_attenuation(params_low)
    A_high = calculate_attenuation(params_high)

    for i, f in enumerate(frequencies):

        # Halva spannet mellan plus- och minusfallet.
        half_range = 0.5 * abs(A_high[i] - A_low[i])

        # Faktisk relativ påverkan på dB/m med just den variation vi antagit.
        rel_effect_percent = 100.0 * half_range / A_nom[i]

        # Normaliserad känslighet:
        #
        # S = (relativ ändring i A) / (relativ ändring i parametern)
        #
        # Exempel:
        # S = 1 betyder att 1 % ändring i parametern ger ungefär
        # 1 % ändring i dB/m.
        normalized_sensitivity = (
            (half_range / A_nom[i]) / rel_change
        )

        rows.append({
            "parameter": parameter,
            "frequency_Hz": f,
            "nominal_dB_per_m": A_nom[i],
            "parameter_rel_change_percent": 100.0 * rel_change,
            "attenuation_low_dB_per_m": A_low[i],
            "attenuation_high_dB_per_m": A_high[i],
            "OAT_half_range_dB_per_m": half_range,
            "OAT_relative_effect_percent": rel_effect_percent,
            "normalized_sensitivity": normalized_sensitivity,
        })


# ----------------------------------------------------------------------
# STEG 7 – SPARA CSV
# ----------------------------------------------------------------------

df = pd.DataFrame(rows)
df.to_csv("synthetic_sensitivity_summary.csv", index=False)


# ----------------------------------------------------------------------
# STEG 8 – SKRIV RESULTAT I TERMINALEN
# ----------------------------------------------------------------------

labels = {
    1e5: "100 kHz",
    1e6: "1 MHz",
    1e7: "10 MHz",
    1e8: "100 MHz",
}

print()
print("==============================================================")
print("SYNTHETISK OAT-KÄNSLIGHETSANALYS")
print("==============================================================")
print()

for i, f in enumerate(frequencies):

    print(f"--- {labels[f]} ---")
    print(f"Nominell dämpning: {A_nom[i]:.6f} dB/m")
    print()

    subset = df[df["frequency_Hz"] == f].copy()
    subset = subset.sort_values(
        "normalized_sensitivity",
        ascending=False
    )

    for _, row in subset.iterrows():
        print(
            f"{row['parameter']:8s} | "
            f"variation +/- {row['parameter_rel_change_percent']:.0f}% | "
            f"påverkan ~ +/- {row['OAT_relative_effect_percent']:.2f}% i dB/m | "
            f"normaliserad känslighet = {row['normalized_sensitivity']:.3f}"
        )

    print()


# ----------------------------------------------------------------------
# STEG 9 – FIGUR 1: NORMALISERAD KÄNSLIGHET
# ----------------------------------------------------------------------

plt.figure(figsize=(8.0, 4.8))

for parameter in REL_CHANGE:
    subset = df[df["parameter"] == parameter]

    plt.semilogx(
        subset["frequency_Hz"],
        subset["normalized_sensitivity"],
        marker="o",
        label=parameter,
    )

plt.xlabel("Frequency [Hz]")
plt.ylabel("Normalized sensitivity [-]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_normalized_sensitivity.png", dpi=200)
plt.close()


# ----------------------------------------------------------------------
# STEG 10 – FIGUR 2: FAKTISK PÅVERKAN MED ANTAGNA VARIATIONER
# ----------------------------------------------------------------------

plt.figure(figsize=(8.0, 4.8))

for parameter in REL_CHANGE:
    subset = df[df["parameter"] == parameter]

    plt.semilogx(
        subset["frequency_Hz"],
        subset["OAT_relative_effect_percent"],
        marker="o",
        label=parameter,
    )

plt.xlabel("Frequency [Hz]")
plt.ylabel("Approx. relative effect on attenuation [%]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_OAT_relative_effect.png", dpi=200)
plt.close()


# ----------------------------------------------------------------------
# KLART
# ----------------------------------------------------------------------
#
# Efter körning får du:
#   synthetic_sensitivity_summary.csv
#   synthetic_normalized_sensitivity.png
#   synthetic_OAT_relative_effect.png
