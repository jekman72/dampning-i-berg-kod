import numpy as np
import scipy.io as sio

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']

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

def at_ref_freqs(item):
    f = np.atleast_1d(item.f)
    er = np.atleast_1d(item.er)
    if len(f) == 0:
        return None
    out = []
    for fr in freqs:
        idx = np.argmin(np.abs(f - fr))
        out.append(er[idx])
    return np.array(out)

def mounting_values(field):
    """Return list of per-mounting 4-vector er values (one vector per independent mounting)."""
    mountings = []
    for series in ['T6', 'T7', 'T8', 'T9']:
        Dseries = getattr(D, series)
        if field not in Dseries._fieldnames:
            continue
        l = getattr(Dseries, field).l
        arr = np.atleast_1d(l)
        if arr.ndim <= 1:
            # shape (2,) effectively, or fewer -> each element is one side, one mounting
            sidearr = arr.reshape(-1)
            for item in sidearr:
                v = at_ref_freqs(item)
                if v is not None:
                    mountings.append(v)
        else:
            nside, nrep = arr.shape
            if series == 'T7':
                # each (side, rep) is an independent remount
                for s in range(nside):
                    for r in range(nrep):
                        v = at_ref_freqs(arr[s, r])
                        if v is not None:
                            mountings.append(v)
            elif series == 'T8':
                # reps within a side are the SAME mounting -> average them first
                for s in range(nside):
                    vs = []
                    for r in range(nrep):
                        v = at_ref_freqs(arr[s, r])
                        if v is not None:
                            vs.append(v)
                    if vs:
                        mountings.append(np.mean(vs, axis=0))
            elif series == 'T9':
                if field in ('gnejs', 'sangis'):
                    # rep0 only = nominal (no gap) mounting, per side
                    for s in range(nside):
                        v = at_ref_freqs(arr[s, 0])
                        if v is not None:
                            mountings.append(v)
                else:
                    for s in range(nside):
                        for r in range(nrep):
                            v = at_ref_freqs(arr[s, r])
                            if v is not None:
                                mountings.append(v)
    return mountings

omega = 2*np.pi*freqs
print(f"{'Prov':12s} {'f':8s} {'n_mont':6s} {'er_real':>8s} {'er_imag':>8s} {'tand':>7s} {'A dB/m':>10s} {'relstd A %':>10s}")
for field, pretty in mapping:
    mounts = mounting_values(field)
    mounts = np.array(mounts)  # shape (n_mountings, 4)
    n = mounts.shape[0]
    for j, lbl in enumerate(flabels):
        vals = mounts[:, j]
        er_mean = np.mean(vals)
        erp = er_mean.real
        erpp = -er_mean.imag
        tand = erpp/erp
        gamma = 1j*omega[j]*np.sqrt(MU0*EPS0*vals)
        gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
        A_vals = 8.685889638*np.real(gamma)
        A_mean = np.mean(A_vals)
        A_std = np.std(A_vals, ddof=1) if n > 1 else 0.0
        relstd = 100*A_std/A_mean if A_mean != 0 else float('nan')
        print(f"{pretty:12s} {lbl:8s} {n:6d} {erp:8.4f} {erpp:8.4f} {tand:7.4f} {A_mean:10.6f} {relstd:10.2f}")
    print()
