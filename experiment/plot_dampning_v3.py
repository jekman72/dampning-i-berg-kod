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

mapping = [
    ("gnejs", "Gnejs"),
    ("granit", "Granit"),
    ("granitv", "Granodiorit"),
    ("sangis", "Gabbro"),
    ("kalkstenr", "Kalksten r"),
    ("kalkstenv", "Kalksten g"),
]

def regrid(item):
    f = np.atleast_1d(item.f)
    er = np.atleast_1d(item.er)
    if len(f) == 0:
        return None
    if len(f) != len(f_ref) or not np.allclose(f, f_ref):
        er = np.interp(f_ref, f, er.real) + 1j*np.interp(f_ref, f, er.imag)
    return er

def mounting_curves(field):
    mountings = []
    for series in ['T6', 'T7', 'T8', 'T9']:
        Dseries = getattr(D, series)
        if field not in Dseries._fieldnames:
            continue
        l = getattr(Dseries, field).l
        arr = np.atleast_1d(l)
        if arr.ndim <= 1:
            for item in arr.reshape(-1):
                v = regrid(item)
                if v is not None:
                    mountings.append(v)
        else:
            nside, nrep = arr.shape
            if series == 'T7':
                for s in range(nside):
                    for r in range(nrep):
                        v = regrid(arr[s, r])
                        if v is not None:
                            mountings.append(v)
            elif series == 'T8':
                for s in range(nside):
                    vs = [regrid(arr[s, r]) for r in range(nrep)]
                    vs = [v for v in vs if v is not None]
                    if vs:
                        mountings.append(np.mean(vs, axis=0))
            elif series == 'T9':
                if field in ('gnejs', 'sangis'):
                    for s in range(nside):
                        v = regrid(arr[s, 0])
                        if v is not None:
                            mountings.append(v)
                else:
                    for s in range(nside):
                        for r in range(nrep):
                            v = regrid(arr[s, r])
                            if v is not None:
                                mountings.append(v)
    return np.array(mountings)

plt.figure(figsize=(8.5, 6.5))
for field, label in mapping:
    mounts = mounting_curves(field)
    print(f"{label}: n_mounting={mounts.shape[0]}")
    er_mean = np.mean(mounts, axis=0)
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
plt.savefig("/private/tmp/claude-502/-Users-jekman-energypilot/84befc90-4ab4-4504-b512-6e2391487863/scratchpad/stenscripts/exp_forlustdata_dampning_v4.png", dpi=150)
print("saved")
