import numpy as np

EPS0 = 8.8541878128e-12

def cpcm(f, eps_inf, dE1, tau1_s, dE2, tau2_s, exp2, m3, tau3_s, c3, sigma0):
    w = 2*np.pi*f
    P1 = dE1/(1+1j*w*tau1_s)
    P2 = dE2/(1+(1j*w*tau2_s)**exp2)   # table gives (1-alpha_P2) directly
    P3 = 1 + (m3/(1-m3))*(1 - 1/(1+(1j*w*tau3_s)**c3))
    eps = eps_inf + P1 + P2 - 1j*(sigma0/(w*EPS0))*P3
    return eps

# exp2 = table's "1-alpha" column value directly (not 1-value)
GR_F01 = dict(eps_inf=5.4, dE1=0.6, tau1_s=3.6e-12, dE2=73.8, tau2_s=0.3e-6, exp2=0.59,
              m3=0.8, tau3_s=5.13e-3, c3=0.49, sigma0=138e-6)
GR_F02 = dict(eps_inf=5.3, dE1=0.7, tau1_s=3.9e-12, dE2=97.6, tau2_s=0.4e-6, exp2=0.61,
              m3=0.8, tau3_s=0.94e-3, c3=0.51, sigma0=59.6e-6)

freqs = [1e5, 1e6, 1e7, 1e8]
expected = {1e5: "62,9 / 78,5", 1e6: "34,5 / 38,2", 1e7: "14,2 / 14,3", 1e8: "8,1 / 8,0"}
print(f"{'f':>8s}  {'F01 er_real':>12s}  {'F02 er_real':>12s}   (rapportens värden: F01/F02)")
for f in freqs:
    e1 = cpcm(f, **GR_F01)
    e2 = cpcm(f, **GR_F02)
    print(f"{f:8.0e}  {e1.real:12.3f}  {e2.real:12.3f}   rapport: {expected[f]}")

print()
print("--- A [dB/m] ---")
MU0 = 4.0e-7*np.pi
def A_dBperm(eps_complex, f):
    w = 2*np.pi*f
    gamma = 1j*w*np.sqrt(MU0*EPS0*eps_complex)
    gamma = -gamma if np.real(gamma) < 0 else gamma
    return 8.685889638*np.real(gamma)

expected_A = {1e5: "0,120 / 0,0685", 1e6: "0,431 / 0,394", 1e7: "2,22 / 2,29", 1e8: "8,43 / 8,56"}
print(f"{'f':>8s}  {'F01 A':>10s}  {'F02 A':>10s}   (rapportens värden: F01/F02)")
for f in freqs:
    e1 = cpcm(f, **GR_F01)
    e2 = cpcm(f, **GR_F02)
    A1 = A_dBperm(e1, f)
    A2 = A_dBperm(e2, f)
    print(f"{f:8.0e}  {A1:10.4f}  {A2:10.4f}   rapport: {expected_A[f]}")
