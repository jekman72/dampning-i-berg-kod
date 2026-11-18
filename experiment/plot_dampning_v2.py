import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']

EPS0 = 8.8541878128e-12
MU0 = 4.0e-7*np.pi

f_ref = D.T6.gnejs.l[0].f
omega = 2*np.pi*f_ref

AIRGAP_SWEEP_SAMPLES = {"gnejs", "sangis"}

def cells(samp_l, field, series):
    out = []
    arr = np.atleast_1d(samp_l)
    flat = list(arr.flat) if arr.ndim > 1 else list(arr)
    if series == 'T9' and field in AIRGAP_SWEEP_SAMPLES:
        # shape (side, rep) with rep = [gap0, 100um, 270um, 500um] -> keep rep0 only
        side_rep = np.atleast_2d(samp_l) if arr.ndim <= 1 else samp_l
        flat = [side_rep[s, 0] for s in range(side_rep.shape[0])]
    return flat

def average_spectrum(field, label):
    all_er = []
    for series in ['T6', 'T7', 'T8', 'T9']:
        Dseries = getattr(D, series)
        if field not in Dseries._fieldnames:
            continue
        samp = getattr(Dseries, field)
        for item in cells(samp.l, field, series):
            f = np.atleast_1d(item.f)
            er = np.atleast_1d(item.er)
            if len(f) == 0:
                continue
            if len(f) != len(f_ref) or not np.allclose(f, f_ref):
                er_re = np.interp(f_ref, f, er.real)
                er_im = np.interp(f_ref, f, er.imag)
                er = er_re + 1j*er_im
            all_er.append(er)
    all_er = np.array(all_er)
    print(f"{label}: n={all_er.shape[0]} curves pooled")
    return np.mean(all_er, axis=0)

mapping = [
    ("gnejs", "Gnejs"),
    ("granit", "Granit"),
    ("granitv", "Granodiorit"),
    ("sangis", "Gabbro"),
    ("kalkstenr", "Kalksten r"),
    ("kalkstenv", "Kalksten g"),
]

plt.figure(figsize=(8.5, 6.5))
for field, label in mapping:
    er_mean = average_spectrum(field, label)
    gamma = 1j*omega*np.sqrt(MU0*EPS0*er_mean)
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    A = 8.685889638*np.real(gamma)
    plt.loglog(f_ref, A, label=label, linewidth=1.3)

plt.xlim(1e5, 1e8)
plt.xlabel("Frekvens [Hz]")
plt.ylabel(r"$A_{\mathrm{dB/m}}$ [dB/m]")
plt.title("Uppmätt dämpning för de sex karakteriserade bergproverna")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("/private/tmp/claude-502/-Users-jekman-energypilot/84befc90-4ab4-4504-b512-6e2391487863/scratchpad/stenscripts/exp_forlustdata_dampning_v3.png", dpi=150)
print("saved")
