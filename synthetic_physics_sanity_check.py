"""
synthetic_physics_sanity_check.py
=================================

SANITY CHECK AV DET SYNTETISKA MATERIALMODELLEN.

Syfte:
Innan vi går vidare med UQ vill vi förstå VAD som faktiskt orsakar
förlusten i vårt syntetiska material vid olika frekvenser.

Vi skriver därför ut:

    eps_r'          reell relativ permittivitet
    eps_r''         dielektrisk förlustdel
    sigma_dc        separat DC-konduktivitet
    sigma_diel      dielektrisk förlust uttryckt som ekvivalent S/m
    sigma_total     sigma_dc + sigma_diel
    andel DC        hur stor del av total elektrisk förlust som kommer från sigma_dc
    andel dielektrisk
    dämpning        dB/m

Detta är fortfarande ett helt SYNTETISKT material.
"""

import numpy as np

from attenuation_model import (
    EPS0,
    debye_eps_r,
    attenuation_db_per_m,
)


# ----------------------------------------------------------------------
# STEG 1 – SAMMA NOMINELLA MATERIAL SOM I VÅRA TIDIGARE SCRIPT
# ----------------------------------------------------------------------

eps_s = 7.0
eps_inf = 5.5
tau_s = 2.0e-7
sigma_dc = 1.0e-4
mu_r = 1.0


# ----------------------------------------------------------------------
# STEG 2 – DE FYRA FREKVENSER VI STUDERAR
# ----------------------------------------------------------------------

frequencies = np.array([
    1e5,   # 100 kHz
    1e6,   # 1 MHz
    1e7,   # 10 MHz
    1e8,   # 100 MHz
], dtype=float)


# ----------------------------------------------------------------------
# STEG 3 – BERÄKNA KOMPLEX PERMITTIVITET MED DEBYE
# ----------------------------------------------------------------------

eps_r = debye_eps_r(
    frequencies,
    eps_s,
    eps_inf,
    tau_s,
)

# Med vår teckenkonvention:
# eps_r* = eps_r' - j eps_r''
#
# Därför:
eps_real = np.real(eps_r)
eps_loss = -np.imag(eps_r)


# ----------------------------------------------------------------------
# STEG 4 – ÖVERSÄTT DIELEKTRISK FÖRLUST TILL EKVIVALENT KONDUKTIVITET
# ----------------------------------------------------------------------
#
# sigma_diel = omega * epsilon_0 * eps_r''
#
# Detta gör att vi kan jämföra två förlustmekanismer i SAMMA enhet:
#
#     sigma_dc    [S/m]
#     sigma_diel  [S/m]

omega = 2.0 * np.pi * frequencies

sigma_diel = omega * EPS0 * eps_loss

sigma_total = sigma_dc + sigma_diel


# ----------------------------------------------------------------------
# STEG 5 – BERÄKNA DÄMPNING
# ----------------------------------------------------------------------

attenuation = attenuation_db_per_m(
    frequencies,
    eps_r,
    sigma_dc,
    mu_r,
)


# ----------------------------------------------------------------------
# STEG 6 – SKRIV RESULTAT
# ----------------------------------------------------------------------

labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

print()
print("==========================================================================")
print("SANITY CHECK – SYNTETISK DEBYE + DC-KONDUKTIVITET")
print("==========================================================================")
print()

# Debye-relaxationens karakteristiska frekvens.
f_relax = 1.0 / (2.0 * np.pi * tau_s)

print(f"Debye relaxation frequency: {f_relax:.6g} Hz = {f_relax/1e6:.3f} MHz")
print()

for i, label in enumerate(labels):

    dc_fraction = sigma_dc / sigma_total[i]
    diel_fraction = sigma_diel[i] / sigma_total[i]

    print(f"--- {label} ---")
    print(f"eps_r'       = {eps_real[i]:.6f}")
    print(f"eps_r''      = {eps_loss[i]:.6f}")
    print(f"sigma_dc     = {sigma_dc:.6e} S/m")
    print(f"sigma_diel   = {sigma_diel[i]:.6e} S/m")
    print(f"sigma_total  = {sigma_total[i]:.6e} S/m")
    print(f"DC fraction  = {100*dc_fraction:.2f} %")
    print(f"diel fraction= {100*diel_fraction:.2f} %")
    print(f"attenuation  = {attenuation[i]:.6f} dB/m")
    print()


# ----------------------------------------------------------------------
# STEG 7 – EN EXTRA KONTROLL AV HÖGFREKVENSBETEENDET
# ----------------------------------------------------------------------
#
# För en enpolig Debye-modell gäller vid mycket hög frekvens:
#
# eps_r'  -> eps_inf
# eps_r'' -> ungefär (eps_s-eps_inf)/(omega*tau)
#
# Därför går eps_r'' mot noll, MEN produkten omega*eps_r''
# kan närma sig ett konstant värde.
#
# Det betyder att den ekvivalenta dielektriska förlustkonduktiviteten
# sigma_diel = omega*epsilon0*eps_r'' inte nödvändigtvis går mot noll
# inom samma approximation.
#
# Den här kontrollen hjälper oss förstå varför eps_s och tau fortfarande
# kan påverka dämpningen högre upp i frekvens i just vår Debye-modell.

sigma_diel_hf_limit = (
    EPS0 * (eps_s - eps_inf) / tau_s
)

print("==========================================================================")
print("HÖGFREKVENSKONTROLL")
print("==========================================================================")
print()
print(
    "Debye high-frequency limit for sigma_diel "
    f"~ {sigma_diel_hf_limit:.6e} S/m"
)
print(
    "sigma_diel at 100 MHz                    "
    f"= {sigma_diel[-1]:.6e} S/m"
)
print()
print("Om dessa ligger nära varandra beter sig Debye-implementationen som väntat.")
