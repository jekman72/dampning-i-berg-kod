"""
KOMMENTERAD TUTORIAL – synthetic_parallel_plate_uncertainty.py

DETTA ÄR STEG 2.

Här simulerar vi en parallellplattsfixtur:

fingerat material
 -> ideal C och G
 -> geometrifel + instrumentosäkerhet
 -> skattad eps_r' och sigma_eff
 -> gamma
 -> dB/m
 -> 95 %-intervall

Alla instrument- och geometriantaganden är fortfarande fingerade.
De ska senare ersättas av verkliga specifikationer och uppmätt
reproducerbarhet.

Viktigt:
En enkel C/G-mätning kan inte automatiskt separera sigma_dc från eps_r''.
Därför arbetar detta exempel med sigma_eff = total elektrisk förlust.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from attenuation_model import (
    EPS0,
    debye_eps_r,
    effective_sigma_from_eps_loss,
    attenuation_db_per_m,
)

# STEG 1: Fast slumpfrö för reproducerbarhet.
SEED = 20260903
# 10 000 simulerade upprepningar av mätningen.
N_MC = 10000

# STEG 2: Frekvenssvep 100 kHz–100 MHz.
f = np.logspace(5, 8, 121)

# STEG 3: Fingerad prov- och fixturgeometri.
# Aktiv elektroddiameter: 50 mm.
D_NOM = 50.0e-3
# Provtjocklek: 10 mm.
d_NOM = 10.0e-3
A_NOM = np.pi * D_NOM**2 / 4.0

# STEG 4: Fingerade standardosäkerheter i geometrin.
u_D = 0.05e-3       # 0.05 mm, 1 sigma
u_d = 0.03e-3       # 0.03 mm, 1 sigma

# STEG 5: Samma fingerade Debye-material som i första exemplet.
eps_s = 7.0
eps_inf = 5.5
tau_s = 2.0e-7
sigma_dc = 1.0e-4
mu_r = 1.0

# Skapa det syntetiska materialets exakta eps_r*(f).
eps_true = debye_eps_r(f, eps_s, eps_inf, tau_s)
eps_real_true = np.real(eps_true)
sigma_eff_true = effective_sigma_from_eps_loss(f, eps_true, sigma_dc)

# STEG 6: Beräkna vad en IDEAL parallellplatta skulle mäta.
C_true = EPS0 * eps_real_true * A_NOM / d_NOM
G_true = sigma_eff_true * A_NOM / d_NOM

# STEG 7: Fingerade instrumentosäkerheter. Dessa ska senare bytas mot verkliga data.
# Relative error floor plus absolute floor.
C_REL = 0.01
C_ABS = 0.01e-12        # 0.01 pF
G_REL = 0.02
G_ABS = 2.0e-9          # 2 nS

# Skapa slumptalsgenerator.
rng = np.random.default_rng(SEED)
# Här lagras slutresultatet dB/m för alla 10 000 simulerade mätningar.
atten_mc = np.empty((N_MC, len(f)))

# STEG 8: Simulera 10 000 möjliga mätningar.
for i in range(N_MC):
    # A: Slumpa möjlig diameter och tjocklek.
    D = rng.normal(D_NOM, u_D)
    d = rng.normal(d_NOM, u_d)
    A = np.pi * D**2 / 4.0

    C_std = np.sqrt((C_REL*C_true)**2 + C_ABS**2)
    G_std = np.sqrt((G_REL*G_true)**2 + G_ABS**2)

    # B: Simulera vad instrumentet faktiskt skulle visa.
    C_meas = rng.normal(C_true, C_std)
    G_meas = rng.normal(G_true, G_std)

    # C: Invertera mätningen: C,G,d,A -> materialparametrar.
    eps_real_est = C_meas * d / (EPS0 * A)
    sigma_eff_est = G_meas * d / A

    # D: sigma_eff innehåller redan hela elektriska förlusten.
    # permittivity and sigma_eff in the propagation model.
    eps_est = eps_real_est.astype(complex)
    atten_mc[i, :] = attenuation_db_per_m(f, eps_est, sigma_eff_est, mu_r)

# STEG 9: Centralt 95 %-intervall för dB/m.
q025, q50, q975 = np.quantile(atten_mc, [0.025, 0.5, 0.975], axis=0)

# STEG 10: Referenskurva utan simulerade mätfel.
a_true = attenuation_db_per_m(
    f,
    eps_real_true.astype(complex),
    sigma_eff_true,
    mu_r,
)

# STEG 11: Spara resultaten till CSV.
df = pd.DataFrame({
    "frequency_Hz": f,
    "attenuation_true_dB_per_m": a_true,
    "attenuation_median_dB_per_m": q50,
    "attenuation_p2p5_dB_per_m": q025,
    "attenuation_p97p5_dB_per_m": q975,
    "relative_95pct_halfwidth": (q975-q025)/(2*np.maximum(q50, 1e-30)),
})
df.to_csv("synthetic_parallel_plate_summary.csv", index=False)

# STEG 12: Rita referens, median och 95 %-intervall.
plt.figure(figsize=(8.0, 4.8))
plt.semilogx(f, a_true, label="Reference")
plt.semilogx(f, q50, label="Monte Carlo median")
plt.fill_between(f, q025, q975, alpha=0.25, label="95 % interval")
plt.xlabel("Frequency [Hz]")
plt.ylabel("Attenuation [dB/m]")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("synthetic_parallel_plate_attenuation.png", dpi=200)
plt.close()

for f0 in [1e5, 1e6, 1e7, 1e8]:
    j = int(np.argmin(np.abs(f - f0)))
    rel = 100.0*(q975[j]-q025[j])/(2.0*q50[j])
    print(
        f"{f[j]:.3g} Hz: reference={a_true[j]:.6g} dB/m, "
        f"median={q50[j]:.6g}, 95%=[{q025[j]:.6g}, {q975[j]:.6g}], "
        f"approx half-width={rel:.2f}%"
    )

# Viktig tolkning:
# Om scriptet exempelvis ger ±4 % betyder det INTE att vår verkliga
# parallellplattsfixtur kommer att ha ±4 % osäkerhet.
# Det gäller endast för de fingerade osäkerheter som anges ovan.
