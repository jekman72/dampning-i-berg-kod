import numpy as np
import scipy.io as sio

d = sio.loadmat('/Users/jekman/Downloads/sten-2/Dm.mat', squeeze_me=True, struct_as_record=False)
er_l = d['er_l']

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7*np.pi
freqs = np.array([1e5, 1e6, 1e7, 1e8])
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]
omega = 2*np.pi*freqs

def A_from_eps(eps_c, om):
    gamma = 1j*om*np.sqrt(MU0*EPS0*eps_c)
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    return 8.685889638*np.real(gamma)

for field, pretty in [("gnejs", "Gnejs"), ("sangis", "Gabbro (Sangis)")]:
    arr = getattr(er_l, field)  # (freq, side, rep, series) series index 2 = T8
    print(f"=== {pretty}: T8 (10 upprepningar, ingen ommontering) ===")
    for j, lbl in enumerate(flabels):
        for side in range(2):
            vals = arr[j, side, :, 2]
            vals = vals[vals != 0]
            n = vals.size
            if n < 2:
                continue
            A_vals = A_from_eps(vals, omega[j])
            m = np.mean(A_vals)
            s = np.std(A_vals, ddof=1)
            print(f"  {lbl} sida{side+1}: n={n}  A_mean={m:.5f} dB/m  relstd={100*s/m:.3f} %")
    print()

print()
print("=== Mellan dagar (T6 vs T7, samma sida, full ommontering+omkalibrering) ===")
for field, pretty in [("gnejs", "Gnejs"), ("sangis", "Gabbro (Sangis)")]:
    arr = getattr(er_l, field)
    print(f"--- {pretty} ---")
    for j, lbl in enumerate(flabels):
        for side in range(2):
            v6 = arr[j, side, :, 0]; v6 = v6[v6 != 0]
            v7 = arr[j, side, :, 1]; v7 = v7[v7 != 0]
            if v6.size == 0 or v7.size == 0:
                continue
            A6 = np.mean(A_from_eps(v6, omega[j]))
            A7 = np.mean(A_from_eps(v7, omega[j]))
            reldiff = 100*(A7-A6)/A6
            print(f"  {lbl} sida{side+1}: A_T6={A6:.5f}  A_T7={A7:.5f}  reldiff={reldiff:+.2f} %")
    print()
