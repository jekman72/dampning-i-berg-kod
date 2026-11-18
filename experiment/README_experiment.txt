Experimentell analyskod (kapitel 6), återskapad 2026-11-18
============================================================

Bakgrund
--------
Dessa skript bearbetar den riktiga mätdatan i ~/Downloads/sten-2/D.mat
och Dm.mat (samma fil finns även i ~/Downloads/sten-3/, identisk
checksumma) och genererar de experimentella tabellerna och figurerna
i kapitel 6 av rapporten (tabell 8, 9, figur 7, 8, 9, luftgaps-
experimentet i avsnitt 6.9, m.m.).

Skripten låg tidigare bara i en tillfällig scratchpad-mapp knuten till
en enskild Claude-sessions (inte versionshanterad, kan rensas av
systemet), och försvann därifrån under arbetet 2026-11-18. De är nu
återskapade ur sessionens transkript (Bash-heredocs och Write-anrop)
och verifierade genom att köras på nytt mot den riktiga datan.

Vilket skript är auktoritativt för vad
---------------------------------------
mounting_table.py
    AUKTORITATIVT för tabell 8 (huvudresultatet, n och relstd(A) per
    bergart och frekvens). Verifierad 2026-11-18: ger exakt samma
    siffror som står i rapporten.

final_table_v3.py, final_table_v4.py
    Tidigare iterationer mot Dm.mat. Namnet "final" är missvisande,
    de ersattes senare av mounting_table.py. Räknar T9:s luftgaps-
    sviep-avläsningar som oberoende monteringar (n=26 för gnejs/gabbro
    i stället för korrekta n=8), vilket INTE stämmer med rapporten.
    Behålls bara för spårbarhet, använd inte för nya resultat.

repeatability_t8.py, repeatability_fig.py
    Underlag för avsnitt 6.7 (reproducerbarhet) och figur 7.

dual_chain_fig.py
    Underlag för figur 9 (dualchain_erpp, VNA- mot laddnings-
    förstärkarkedjan i det korsvaliderade området).

plot_dampning.py, plot_dampning_v2.py, plot_dampning_v3.py
    Iterationer för figur 8 (beräknad materialdämpning). v3 är den
    senaste.

kk_check.py, kk_check2.py
    Kramers-Kronig-konsistenskontroll, stödde diskussionen av
    kalibreringsfaktorn i avsnitt 6.5/6.8.

fit_debye.py
    Debye-anpassning till gnejsdata, underlag för tabell 2 (synthetic
    material parameters i kapitel 5) och rerun_mc.py/rerun_mc2.py.

rerun_mc.py, rerun_mc2.py
    Monte Carlo-körningar för den syntetiska osäkerhetsanalysen i
    kapitel 5 (tabell 3, 4), med gnejs-anpassade Debye-parametrar.

analyze3.py, check_shapes.py, repro_check.py
    Mindre utforskande/felsökningsskript (datastruktur, grundläggande
    konsistenskontroller). Inte direkt underlag för någon enskild
    tabell/figur.

Körning
-------
Kräver numpy, scipy, matplotlib. Skripten pekar på
/Users/jekman/Downloads/sten-2/{D,Dm}.mat. Kör t.ex.:

    python3 mounting_table.py

Status
------
Detta är den enda kända kopian av dessa skript. Committa denna mapp
tillsammans med resten av Dämpning_i_berg-katalogen till en riktig
git-historik snarast, så att den här situationen inte upprepas.
