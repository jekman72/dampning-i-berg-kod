import numpy as np
import scipy.io as sio

d = sio.loadmat('/Users/jekman/Downloads/sten-2/Dm.mat', squeeze_me=True, struct_as_record=False)
er_l = d['er_l']

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7*np.pi

freqs = np.array([1e5, 1e6, 1e7, 1e8])
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

mapping = [
    ("gnejs", "Gnejs"),
    ("granit", "Granit"),
    ("granitv", "Granodiorit"),
    ("sangis", "Gabbro"),
    ("kalkstenr", "Kalksten r"),
    ("kalkstenv", "Kalksten g"),
]

# T9 series index (0-based, last axis) = 3 (fieldnames order T6,T7,T8,T9).
# For gnejs/sangis, T9 reps 1..3 are a deliberate air-gap sweep (100/270/500 um),
# not repeat measurements at nominal (zero-gap) mounting -> exclude from pooling.
AIRGAP_SWEEP_SAMPLES = {"gnejs", "sangis"}
T9_SERIES_IDX = 3

omega = 2*np.pi*freqs

print(f"{'Prov':12s} {'f':8s} {'n':4s} {'er_real':>8s} {'er_imag':>8s} {'tand':>7s} {'A dB/m':>9s} {'relstd A %':>10s}")
for field, pretty in mapping:
    arr = getattr(er_l, field).copy()
    # arr shape: (freq, side, rep, series)
    if field in AIRGAP_SWEEP_SAMPLES and arr.ndim == 4 and arr.shape[-1] > T9_SERIES_IDX:
        arr[:, :, 1:, T9_SERIES_IDX] = 0  # zero out airgap-sweep reps (keep only rep0 = no gap)

    for j, lbl in enumerate(flabels):
        row = arr[j].reshape(-1)
        vals = row[row != 0]
        n = vals.size
        er_mean = np.mean(vals)
        erp = er_mean.real
        erpp = -er_mean.imag
        tand = erpp/erp

        eps_c = vals
        gamma = 1j*omega[j]*np.sqrt(MU0*EPS0*eps_c)
        gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
        A_vals = 8.685889638*np.real(gamma)
        A_mean = np.mean(A_vals)
        A_std = np.std(A_vals, ddof=1) if n > 1 else 0.0
        relstd = 100*A_std/A_mean if A_mean != 0 else float('nan')

        print(f"{pretty:12s} {lbl:8s} {n:4d} {erp:8.3f} {erpp:8.3f} {tand:7.4f} {A_mean:9.4f} {relstd:10.2f}")
    print()
