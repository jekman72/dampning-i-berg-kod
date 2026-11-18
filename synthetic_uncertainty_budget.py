"""
synthetic_uncertainty_budget.py
===============================

SYNTETISK UNCERTAINTY BUDGET FÖR MATERIALDÄMPNING.

Syfte
-----
Vi har redan gjort två saker:

1. Monte Carlo:
   Hur stor blir den TOTALA spridningen i dB/m när alla parametrar
   varierar samtidigt?

2. OAT-känslighetsanalys:
   Hur känslig är dB/m för en parameter i taget?

Nu vill vi kombinera dessa idéer och uppskatta hur stor del av variansen
i dB/m som kan tillskrivas var och en av parametrarna:

    eps_s
    eps_inf
    tau_s
    sigma_dc

Metod
-----
Vi använder en enkel variance-based "one-source-at-a-time" analys:

A. Kör en full Monte Carlo där ALLA parametrar varierar.
   Detta ger total varians Var(A).

B. Kör fyra separata Monte Carlo-analyser där endast EN parameter
   varierar åt gången och alla andra hålls nominella.

C. För varje parameter beräknas:

       contribution_raw = Var(A | endast denna parameter varierar)
                          / Var(A | alla parametrar varierar)

Detta är ett praktiskt och pedagogiskt mått på parameterbidrag.

VIKTIG BEGRÄNSNING
------------------
Eftersom modellen är icke-linjär och parametrarna kan samverka kommer
de separata variansbidragen inte nödvändigtvis summera exakt till 100 %.

Därför redovisar vi både:
    - rått variansbidrag [% av full Monte Carlo-varians]
    - normaliserat bidrag [% av summan av de separata bidragen]

Detta är INTE en full Sobol-analys. Det är en transparent första
uncertainty budget som passar vårt syntetiska metodexempel.

Alla materialparametrar och osäkerheter är FINGERADE.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from attenuation_model import debye_eps_r, attenuation_db_per_m


# ----------------------------------------------------------------------
# STEG 1 – REPRODUCERBARHET OCH ANTAL MONTE CARLO-REALISATIONER
# ----------------------------------------------------------------------

SEED = 20260904

# 50 000 realisationer ger stabilare variansskattningar än tidigare
# 20 000, men är fortfarande lätt att köra på en vanlig Mac.
N_MC = 50000

rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------
# STEG 2 – FREKVENSER
# ----------------------------------------------------------------------

frequencies = np.array([
    1e5,   # 100 kHz
    1e6,   # 1 MHz
    1e7,   # 10 MHz
    1e8,   # 100 MHz
], dtype=float)

frequency_labels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]


# ----------------------------------------------------------------------
# STEG 3 – SAMMA NOMINELLA SYNTETISKA MATERIAL SOM TIDIGARE
# ----------------------------------------------------------------------

NOMINAL = {
    "eps_s": 7.0,
    "eps_inf": 5.5,
    "tau_s": 2.0e-7,
    "sigma_dc": 1.0e-4,
    "mu_r": 1.0,
}


# ----------------------------------------------------------------------
# STEG 4 – SAMMA FINGERADE STANDARDOSÄKERHETER SOM TIDIGARE
# ----------------------------------------------------------------------

UNC = {
    "eps_s_rel": 0.05,     # 5 %
    "eps_inf_rel": 0.05,   # 5 %
    "tau_rel": 0.20,       # 20 %
    "sigma_rel": 0.25,     # 25 %
}


# ----------------------------------------------------------------------
# STEG 5 – HJÄLPFUNKTIONER FÖR SANNOLIKHETSFÖRDELNINGAR
# ----------------------------------------------------------------------

def positive_normal(mean, rel_std, n):
    """
    Normalfördelning med standardavvikelse = mean * rel_std.
    Negativa extremvärden klipps eftersom parametrarna ska vara positiva.
    """
    x = rng.normal(mean, abs(mean) * rel_std, n)
    return np.clip(x, np.finfo(float).tiny, None)


def lognormal_from_rel_std(median, rel_std, n):
    """
    Lognormal fördelning för strikt positiva parametrar.
    """
    s = np.sqrt(np.log(1.0 + rel_std**2))

    return rng.lognormal(
        mean=np.log(median),
        sigma=s,
        size=n
    )


# ----------------------------------------------------------------------
# STEG 6 – FUNKTION SOM BERÄKNAR dB/m FÖR MÅNGA MATERIAL SAMTIDIGT
# ----------------------------------------------------------------------

def calculate_samples(eps_s, eps_inf, tau_s, sigma_dc):
    """
    Beräkna dämpning [dB/m] för N realisationer vid våra fyra frekvenser.

    Indata kan vara arrays med N värden.
    Resultatet får formen:
        N x 4
    """

    n = len(eps_s)

    result = np.empty((n, len(frequencies)))

    for i in range(n):

        eps_r = debye_eps_r(
            frequencies,
            eps_s[i],
            eps_inf[i],
            tau_s[i]
        )

        result[i, :] = attenuation_db_per_m(
            frequencies,
            eps_r,
            sigma_dc[i],
            NOMINAL["mu_r"]
        )

    return result


# ----------------------------------------------------------------------
# STEG 7 – SKAPA FULL MONTE CARLO: ALLA PARAMETRAR VARIERAR
# ----------------------------------------------------------------------

eps_s_all = positive_normal(
    NOMINAL["eps_s"],
    UNC["eps_s_rel"],
    N_MC
)

eps_inf_all = positive_normal(
    NOMINAL["eps_inf"],
    UNC["eps_inf_rel"],
    N_MC
)

# Håll Debye-fallet fysiskt rimligt: eps_s >= eps_inf.
swap = eps_s_all < eps_inf_all

if np.any(swap):
    mid = 0.5 * (eps_s_all[swap] + eps_inf_all[swap])
    delta = 0.5 * np.abs(eps_s_all[swap] - eps_inf_all[swap])

    eps_s_all[swap] = mid + delta
    eps_inf_all[swap] = mid - delta

tau_all = lognormal_from_rel_std(
    NOMINAL["tau_s"],
    UNC["tau_rel"],
    N_MC
)

sigma_all = lognormal_from_rel_std(
    NOMINAL["sigma_dc"],
    UNC["sigma_rel"],
    N_MC
)

A_all = calculate_samples(
    eps_s_all,
    eps_inf_all,
    tau_all,
    sigma_all
)

# Total varians i slutstorheten dB/m vid varje frekvens.
var_total = np.var(A_all, axis=0, ddof=1)

# Standardavvikelse i dB/m.
std_total = np.sqrt(var_total)

# 95 %-intervall från full Monte Carlo.
q025_all, q50_all, q975_all = np.quantile(
    A_all,
    [0.025, 0.50, 0.975],
    axis=0
)


# ----------------------------------------------------------------------
# STEG 8 – SEPARATA MONTE CARLO-KÖRNINGAR
# ----------------------------------------------------------------------
#
# Nu varierar vi EN parameter i taget.
# Alla andra hålls exakt på nominellt värde.
#
# På så sätt ser vi hur mycket varians just den parametern skapar.

parameters = ["eps_s", "eps_inf", "tau_s", "sigma_dc"]

individual_variances = {}


# ---- eps_s varierar ---------------------------------------------------

eps_s_only = positive_normal(
    NOMINAL["eps_s"],
    UNC["eps_s_rel"],
    N_MC
)

A_eps_s = calculate_samples(
    eps_s_only,
    np.full(N_MC, NOMINAL["eps_inf"]),
    np.full(N_MC, NOMINAL["tau_s"]),
    np.full(N_MC, NOMINAL["sigma_dc"])
)

individual_variances["eps_s"] = np.var(
    A_eps_s,
    axis=0,
    ddof=1
)


# ---- eps_inf varierar -------------------------------------------------

eps_inf_only = positive_normal(
    NOMINAL["eps_inf"],
    UNC["eps_inf_rel"],
    N_MC
)

A_eps_inf = calculate_samples(
    np.full(N_MC, NOMINAL["eps_s"]),
    eps_inf_only,
    np.full(N_MC, NOMINAL["tau_s"]),
    np.full(N_MC, NOMINAL["sigma_dc"])
)

individual_variances["eps_inf"] = np.var(
    A_eps_inf,
    axis=0,
    ddof=1
)


# ---- tau varierar -----------------------------------------------------

tau_only = lognormal_from_rel_std(
    NOMINAL["tau_s"],
    UNC["tau_rel"],
    N_MC
)

A_tau = calculate_samples(
    np.full(N_MC, NOMINAL["eps_s"]),
    np.full(N_MC, NOMINAL["eps_inf"]),
    tau_only,
    np.full(N_MC, NOMINAL["sigma_dc"])
)

individual_variances["tau_s"] = np.var(
    A_tau,
    axis=0,
    ddof=1
)


# ---- sigma varierar ---------------------------------------------------

sigma_only = lognormal_from_rel_std(
    NOMINAL["sigma_dc"],
    UNC["sigma_rel"],
    N_MC
)

A_sigma = calculate_samples(
    np.full(N_MC, NOMINAL["eps_s"]),
    np.full(N_MC, NOMINAL["eps_inf"]),
    np.full(N_MC, NOMINAL["tau_s"]),
    sigma_only
)

individual_variances["sigma_dc"] = np.var(
    A_sigma,
    axis=0,
    ddof=1
)


# ----------------------------------------------------------------------
# STEG 9 – BYGG UNCERTAINTY BUDGET
# ----------------------------------------------------------------------

rows = []

for j, f in enumerate(frequencies):

    # Summan av de fyra separata variansbidragen.
    sum_individual = sum(
        individual_variances[p][j]
        for p in parameters
    )

    for p in parameters:

        var_p = individual_variances[p][j]

        # Rått bidrag jämfört med den fulla Monte Carlo-variansen.
        raw_percent = (
            100.0 * var_p / var_total[j]
            if var_total[j] > 0 else np.nan
        )

        # Normaliserat bidrag så att de fyra posterna summerar till 100 %.
        normalized_percent = (
            100.0 * var_p / sum_individual
            if sum_individual > 0 else np.nan
        )

        rows.append({
            "frequency_Hz": f,
            "frequency_label": frequency_labels[j],
            "parameter": p,
            "parameter_variance_dB2_per_m2": var_p,
            "full_MC_variance_dB2_per_m2": var_total[j],
            "raw_variance_contribution_percent": raw_percent,
            "normalized_budget_percent": normalized_percent,
        })


budget = pd.DataFrame(rows)

budget.to_csv(
    "synthetic_uncertainty_budget.csv",
    index=False
)


# ----------------------------------------------------------------------
# STEG 10 – SPARA ÄVEN FULL MONTE CARLO-SAMMANFATTNING
# ----------------------------------------------------------------------

summary = pd.DataFrame({
    "frequency_Hz": frequencies,
    "frequency_label": frequency_labels,
    "median_dB_per_m": q50_all,
    "p2p5_dB_per_m": q025_all,
    "p97p5_dB_per_m": q975_all,
    "standard_deviation_dB_per_m": std_total,
})

summary.to_csv(
    "synthetic_uncertainty_budget_summary.csv",
    index=False
)


# ----------------------------------------------------------------------
# STEG 11 – SKRIV UNCERTAINTY BUDGET I TERMINALEN
# ----------------------------------------------------------------------

print()
print("======================================================================")
print("SYNTHETISK UNCERTAINTY BUDGET")
print("======================================================================")
print()

for j, f in enumerate(frequencies):

    print(f"--- {frequency_labels[j]} ---")

    print(
        f"Full Monte Carlo: median={q50_all[j]:.6f} dB/m, "
        f"95%=[{q025_all[j]:.6f}, {q975_all[j]:.6f}]"
    )

    print(
        f"Standardavvikelse i dB/m = {std_total[j]:.6f}"
    )

    print()

    subset = budget[
        budget["frequency_Hz"] == f
    ].copy()

    subset = subset.sort_values(
        "normalized_budget_percent",
        ascending=False
    )

    for _, row in subset.iterrows():

        print(
            f"{row['parameter']:8s} | "
            f"normaliserat budgetbidrag = "
            f"{row['normalized_budget_percent']:6.2f}% | "
            f"rått variansbidrag/full MC = "
            f"{row['raw_variance_contribution_percent']:6.2f}%"
        )

    # Kontrollsumma.
    print(
        "Summa normaliserade bidrag = "
        f"{subset['normalized_budget_percent'].sum():.2f}%"
    )

    # Den råa summan visar hur väl den enkla additiva budgeten
    # reproducerar full Monte Carlo-varians.
    print(
        "Summa råa separata bidrag/full MC = "
        f"{subset['raw_variance_contribution_percent'].sum():.2f}%"
    )

    print()


# ----------------------------------------------------------------------
# STEG 12 – FIGUR: NORMALISERAD UNCERTAINTY BUDGET
# ----------------------------------------------------------------------
#
# Vi gör ett stapeldiagram per frekvens.
# Varje stapel visar hur den normaliserade variansbudgeten fördelas.

pivot = budget.pivot(
    index="frequency_label",
    columns="parameter",
    values="normalized_budget_percent"
)

# Behåll önskad frekvensordning.
pivot = pivot.reindex(frequency_labels)

ax = pivot.plot(
    kind="bar",
    stacked=True,
    figsize=(8.5, 5.0)
)

ax.set_xlabel("Frequency")
ax.set_ylabel("Normalized uncertainty budget [%]")
ax.set_ylim(0, 100)
ax.legend(title="Parameter")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "synthetic_uncertainty_budget.png",
    dpi=200
)

plt.close()


# ----------------------------------------------------------------------
# STEG 13 – VIKTIG TOLKNING
# ----------------------------------------------------------------------
#
# Om exempelvis sigma_dc får 90 % vid 100 kHz betyder det:
#
# "Med de osäkerheter vi har antagit i DETTA syntetiska exempel står
# sigma_dc för ungefär 90 % av summan av de separata variansbidragen
# till dB/m vid 100 kHz."
#
# Det betyder INTE:
# "90 % av osäkerheten i en verklig granitmätning kommer från sigma."
#
# Den slutsatsen får vi först när vi har verkliga osäkerheter från:
#   instrument
#   fixtur
#   provgeometri
#   reproducerbarhet
#   materialvariation
#   parameterextraktion
#
# Detta script är alltså mallen för den framtida experimentella
# uncertainty budgeten.
