Oberoende verifieringsskript, 2026-11-29
=========================================

Dessa två skript är inte underlag för någon tabell eller figur i
rapporten. De är fristående oberoende kontroller av beräkningskoden,
tillagda som svar på FOI/FORTV:s återkoppling 2026-11-27 (fråga om
hur AI-assisterad kod kontrollerats mot osäkerhetsanalysen).

synthetic_uq_analytical_crosscheck.py
    Jämför Monte Carlo-koden för det syntetiska gnejsexemplet
    (kapitel 5, tabell 2) mot en analytisk, linjäriserad
    felpropagering (standardmetoden inom mätosäkerhet, GUM-metoden).
    Två oberoende metoder, inte samma kod. Avvikelse 0,5-11 % mellan
    metoderna vid de fyra referensfrekvenserna, väntat givet de
    relativt stora antagna osäkerheterna (20-25 %) i tau och sigma_dc.

bore2025_cpcm_crosscheck.py
    Återskapar Bore m.fl. (2025) publicerade CPCM-modell (deras
    ekvation 23, tabell 3, theta1-raden för GR-F01/GR-F02) helt från
    grunden, oberoende av rapportens egen kod, och jämför mot
    tabell 9 (own_granite_vs_bore) i rapporten. Reproducerar
    tabellens värden för både er' och A[dB/m] inom avrundnings-
    precision för alla fyra referensfrekvenser. Kräver ingen extern
    data, bara siffrorna från artikelns tabell 3 (hårdkodade i
    skriptet).

Bore, T. et al. (2025), "Coaxial method to investigate broadband
dielectric properties of rocks over the 5 Hz to 3 GHz frequency
range", Journal of Rock Mechanics and Geotechnical Engineering,
17(11), 6837-6852, doi:10.1016/j.jrmge.2025.04.024. Open access.
