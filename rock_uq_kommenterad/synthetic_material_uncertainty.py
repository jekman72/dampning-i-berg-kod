"""
KOMMENTERAD TUTORIAL – synthetic_material_uncertainty.py

BÖRJA MED DEN HÄR FILEN.

Syfte:
Visa hur antagen osäkerhet i fingerade materialparametrar fortplantas
till osäkerhet i beräknad materialdämpning [dB/m].

Kedjan:
eps_s, eps_inf, tau, sigma
 -> eps_r*(f)
 -> gamma(f)
 -> alpha(f)
 -> dB/m
 -> median och 95 %-intervall

Detta är INTE ännu UQ för en verklig mätfixtur.
Alla numeriska materialvärden och osäkerheter är fingerade.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from attenuation_model import debye_eps_r, attenuation_db_per_m

# STEG 1: Fast slumpfrö gör körningen reproducerbar.
# Om vi inte ändrar SEED får vi samma Monte Carlo-slump varje gång.
SEED = 20260902
# Vi skapar 20 000 möjliga material.
# Varje material får lite olika eps_s, eps_inf, tau och sigma.
N_MC = 20000

# STEG 2: Frekvensvektor.
# 10^5 Hz = 100 kHz och 10^8 Hz = 100 MHz.
# 181 punkter fördelas logaritmiskt mellan dessa gränser.
f = np.logspace(5, 8, 181)

# STEG 3: Nominellt syntetiskt material.
# OBS: Detta är INTE uppmätta granitdata.
# eps_s    = Debye-modellens lågfrekvensgräns
# eps_inf  = högfrekvensgräns
# tau_s    = relaxationstid [s]
# sigma_dc = DC-konduktivitet [S/m]
# mu_r     = relativ permeabilitet
NOMINAL = {
    "eps_s": 7.0,
    "eps_inf": 5.5,
    "tau_s": 2.0e-7,
    "sigma_dc": 1.0e-4,
    "mu_r": 1.0,
}

# STEG 4: Fingerade relativa STANDARDosäkerheter, ungefär 1 sigma.
# 0.05 = 5 %, 0.20 = 20 %, osv.
# Dessa värden ska senare ersättas av experimentellt motiverade värden.
UNC = {
    "eps_s_rel": 0.05,
    "eps_inf_rel": 0.05,
    "tau_rel": 0.20,
    "sigma_rel": 0.25,
}

rng = np.random.default_rng(SEED)

# STEG 5: Hjälpfunktion för normalfördelade positiva parametrar.
def positive_normal(mean, rel_std, n):
    x = rng.normal(mean, abs(mean) * rel_std, n)
    return np.clip(x, np.finfo(float).tiny, None)

# Lognormal används för tau och sigma eftersom de måste vara positiva.
def lognormal_from_rel_std(median, rel_std, n):
    # Approximate log-space sigma from coefficient of variation
    s = np.sqrt(np.log(1.0 + rel_std**2))
    return rng.lognormal(mean=np.log(median), sigma=s, size=n)

# STEG 6: Dra 20 000 möjliga värden på eps_s.
eps_s = positive_normal(NOMINAL["eps_s"], UNC["eps_s_rel"], N_MC)
# Dra 20 000 möjliga värden på eps_inf.
eps_inf = positive_normal(NOMINAL["eps_inf"], UNC["eps_inf_rel"], N_MC)

# Enforce eps_s >= eps_inf so each realization remains physically sensible.
swap = eps_s < eps_inf
if np.any(swap):
    mid = 0.5 * (eps_s[swap] + eps_inf[swap])
    delta = 0.5 * np.abs(eps_s[swap] - eps_inf[swap])
    eps_s[swap] = mid + delta
    eps_inf[swap] = mid - delta

# Dra 20 000 möjliga relaxationstider.
tau_s = lognormal_from_rel_std(NOMINAL["tau_s"], UNC["tau_rel"], N_MC)
# Dra 20 000 möjliga konduktiviteter.
sigma_dc = lognormal_from_rel_std(NOMINAL["sigma_dc"], UNC["sigma_rel"], N_MC)

# STEG 7: Här lagrar vi slutresultatet dB/m.
# Matrisen har 20 000 rader (realisationer) och 181 kolumner (frekvenser).
samples = np.empty((N_MC, len(f)), dtype=float)
# Huvudloopen: kör hela fysikkedjan för varje möjligt material.
for i in range(N_MC):
    # A: Debye-parametrar -> komplex eps_r*(f).
    eps_r = debye_eps_r(f, eps_s[i], eps_inf[i], tau_s[i])
    # B: eps_r*(f) + sigma -> gamma -> alpha -> dB/m.
    samples[i, :] = attenuation_db_per_m(
        f, eps_r, sigma_dc[i], NOMINAL["mu_r"]
    )

# STEG 8: Sammanfatta Monte Carlo-fördelningen vid varje frekvens.
# q025 = 2,5-percentil, q50 = median, q975 = 97,5-percentil.
# q025...q975 är alltså det centrala 95 %-intervallet.
q025, q50, q975 = np.quantile(samples, [0.025, 0.5, 0.975], axis=0)

# STEG 9: Nominell referenskurva utan slumpning.
eps_nom = debye_eps_r(
    f, NOMINAL["eps_s"], NOMINAL["eps_inf"], NOMINAL["tau_s"]
)
a_nom = attenuation_db_per_m(f, eps_nom, NOMINAL["sigma_dc"], NOMINAL["mu_r"])

# STEG 10: Lägg resultaten i en tabell som sparas till CSV.
df = pd.DataFrame({
    "frequency_Hz": f,
    "attenuation_nominal_dB_per_m": a_nom,
    "attenuation_median_dB_per_m": q50,
    "attenuation_p2p5_dB_per_m": q025,
    "attenuation_p97p5_dB_per_m": q975,
})
df.to_csv("synthetic_material_summary.csv", index=False)

# STEG 11: Rita median, 95 %-intervall och nominell kurva.
plt.figure(figsize=(8.0, 4.8))
plt.semilogx(f, q50, label="Median")
plt.fill_between(f, q025, q975, alpha=0.25, label="95 % interval")
plt.semilogx(f, a_nom, linestyle="--", label="Nominal")
plt.xlabel("Frequency [Hz]")
plt.ylabel("Attenuation [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_material_attenuation.png", dpi=200)
plt.close()

# STEG 12: Skriv fyra lättolkade kontrollpunkter i Terminal.
for f0 in [1e5, 1e6, 1e7, 1e8]:
    j = int(np.argmin(np.abs(f - f0)))
    print(
        f"{f[j]:.3g} Hz: nominal={a_nom[j]:.6g} dB/m, "
        f"median={q50[j]:.6g}, 95%=[{q025[j]:.6g}, {q975[j]:.6g}]"
    )

# KLART.
# Efter körning:
#   synthetic_material_summary.csv
#   synthetic_material_attenuation.png
#
# Viktig tolkning:
# 95 %-intervallet är INTE noggrannheten hos vår framtida fixtur.
# Det visar bara effekten av de osäkerheter vi antagit ovan.
