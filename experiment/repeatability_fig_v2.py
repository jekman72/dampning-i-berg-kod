import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']

mapping = [
    ("gnejs", "Gnejs", "C0"),
    ("granit", "Granit", "C1"),
    ("granitv", "Granodiorit", "C2"),
    ("sangis", "Gabbro", "C3"),
    ("kalkstenr", "Kalksten r", "C4"),
    ("kalkstenv", "Kalksten g", "C5"),
]

FS = 15
plt.rcParams.update({
    "font.size": FS,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS - 1,
    "ytick.labelsize": FS - 1,
    "legend.fontsize": FS - 2,
})

# Figure A: side1, T6 (solid) vs T7 (dashed)
figA, ax = plt.subplots(figsize=(8, 5.5))
for field, label, color in mapping:
    for series, ls in [('T6', '-'), ('T7', '--')]:
        Dseries = getattr(D, series)
        if field not in Dseries._fieldnames:
            continue
        l = getattr(Dseries, field).l
        item = np.atleast_1d(l).reshape(-1)[0] if np.atleast_1d(l).ndim == 1 else l[0, 0]
        f = np.atleast_1d(item.f)
        er = np.atleast_1d(item.er)
        if len(f) == 0:
            continue
        ax.semilogx(f, er.real, ls, color=color, linewidth=1.4,
                    label=f"{label} ({series})" if series == 'T6' else None)
ax.set_xlabel("Frekvens [Hz]")
ax.set_ylabel(r"$\varepsilon_r'$")
ax.set_title("Samma sida, mellan mätomgångar (T6 heldragen, T7 streckad)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=FS - 2, ncol=2)
plt.tight_layout()
outA = "exp_repeterbarhet_mellan.png"
plt.savefig(outA, dpi=150)
print("saved", outA)

# Figure B: T6, side1 (solid) vs side2 (dashed)
figB, ax = plt.subplots(figsize=(8, 5.5))
for field, label, color in mapping:
    Dseries = D.T6
    if field not in Dseries._fieldnames:
        continue
    l = getattr(Dseries, field).l
    arr = np.atleast_1d(l)
    for side in range(min(2, arr.shape[0] if arr.ndim > 0 else 1)):
        item = arr[side] if arr.ndim == 1 else arr[side, 0]
        f = np.atleast_1d(item.f)
        er = np.atleast_1d(item.er)
        if len(f) == 0:
            continue
        ls = '-' if side == 0 else '--'
        ax.semilogx(f, er.real, ls, color=color, linewidth=1.4,
                    label=label if side == 0 else None)
ax.set_xlabel("Frekvens [Hz]")
ax.set_ylabel(r"$\varepsilon_r'$")
ax.set_title("Inom mätomgång T6, sida 1 (heldragen) vs sida 2 (streckad)")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=FS - 2, ncol=2)
plt.tight_layout()
outB = "exp_repeterbarhet_sida.png"
plt.savefig(outB, dpi=150)
print("saved", outB)
