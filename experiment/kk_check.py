import numpy as np
import scipy.io as sio

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']

mapping = [
    ("gnejs", "Gnejs"),
    ("granit", "Granit"),
    ("granitv", "Granodiorit"),
    ("sangis", "Gabbro"),
    ("kalkstenr", "Kalksten r"),
    ("kalkstenv", "Kalksten g"),
]

f_ref = D.T6.gnejs.l[0].f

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

freqs = [1e5, 1e6, 1e7, 1e8]
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]
lnw = np.log(2*np.pi*f_ref)

for field, label in mapping:
    mounts = mounting_curves(field)
    er_mean = np.mean(mounts, axis=0)
    erp = er_mean.real
    erpp_meas = -er_mean.imag
    # numerical derivative d(erp)/d(ln w)
    derp = np.gradient(erp, lnw)
    erpp_kk = -(np.pi/2) * derp
    print(f"--- {label} ---")
    for fr, lbl in zip(freqs, flabels):
        idx = np.argmin(np.abs(f_ref - fr))
        m = erpp_meas[idx]
        k = erpp_kk[idx]
        ratio = m/k if k != 0 else float('nan')
        print(f"  {lbl}: er''_meas={m:.4f}  er''_KK={k:.4f}  meas/KK={ratio:.2f}")
