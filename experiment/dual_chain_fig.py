import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']

mapping = [
    ("gnejs", "Gnejs"), ("granit", "Granit"), ("granitv", "Granodiorit"),
    ("sangis", "Gabbro"), ("kalkstenr", "Kalksten r"), ("kalkstenv", "Kalksten g"),
]

f_ref = D.T6.gnejs.l[0].f

def regrid(item):
    f = np.atleast_1d(item.f); er = np.atleast_1d(item.er)
    if len(f) == 0: return None
    if len(f) != len(f_ref) or not np.allclose(f, f_ref):
        er = np.interp(f_ref, f, er.real) + 1j*np.interp(f_ref, f, er.imag)
    return er

def mounting_curves(field, chain):
    mountings = []
    for series in ['T6', 'T7', 'T8', 'T9']:
        Dseries = getattr(D, series)
        if field not in Dseries._fieldnames: continue
        samp = getattr(Dseries, field)
        if not hasattr(samp, chain):
            continue
        l = getattr(samp, chain)
        arr = np.atleast_1d(l)
        if arr.size == 0:
            continue
        if arr.ndim <= 1:
            for item in arr.reshape(-1):
                v = regrid(item)
                if v is not None: mountings.append(v)
        else:
            nside, nrep = arr.shape
            if series == 'T7':
                for s in range(nside):
                    for r in range(nrep):
                        v = regrid(arr[s, r])
                        if v is not None: mountings.append(v)
            elif series == 'T8':
                for s in range(nside):
                    vs = [regrid(arr[s, r]) for r in range(nrep)]
                    vs = [v for v in vs if v is not None]
                    if vs: mountings.append(np.mean(vs, axis=0))
            elif series == 'T9':
                if field in ('gnejs', 'sangis'):
                    for s in range(nside):
                        v = regrid(arr[s, 0])
                        if v is not None: mountings.append(v)
                else:
                    for s in range(nside):
                        for r in range(nrep):
                            v = regrid(arr[s, r])
                            if v is not None: mountings.append(v)
    return np.array(mountings) if mountings else None

mask = (f_ref >= 1.5e6) & (f_ref <= 17e6)
fband = f_ref[mask]

plt.figure(figsize=(8.5, 6))
colors = plt.cm.tab10(np.linspace(0,1,6))
for (field, label), color in zip(mapping, colors):
    l_mounts = mounting_curves(field, 'l')
    h_mounts = mounting_curves(field, 'h')
    if l_mounts is None or h_mounts is None:
        print(f"{label}: missing chain data, skipping (L={l_mounts is not None}, H={h_mounts is not None})")
        continue
    erpp_l = -np.mean(l_mounts, axis=0).imag
    erpp_h = -np.mean(h_mounts, axis=0).imag
    plt.semilogx(fband, erpp_l[mask], '-', color=color, linewidth=1.3, label=f"{label} (L)")
    plt.semilogx(fband, erpp_h[mask], '--', color=color, linewidth=1.1, label=f"{label} (H)")

plt.xlabel("Frekvens [Hz]")
plt.ylabel(r"$\varepsilon_r''$")
plt.title(r"$\varepsilon_r''$ fr\aa n b\aa da m\"atkedjor, 1,5--17 MHz")
plt.grid(True, which="both", alpha=0.3)
plt.legend(fontsize=7, ncol=2)
plt.tight_layout()
out = "/private/tmp/claude-502/-Users-jekman-energypilot/84befc90-4ab4-4504-b512-6e2391487863/scratchpad/stenscripts/dual_chain_erpp.png"
plt.savefig(out, dpi=150)
print("saved", out)
