import numpy as np
import scipy.io as sio

d = sio.loadmat('/Users/jekman/Downloads/sten-2/Dm.mat', squeeze_me=True, struct_as_record=False)
er_l = d['er_l']

freqs = [1e5, 1e6, 1e7, 1e8]
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

mapping = [("gnejs","Gnejs"), ("granit","Granit"), ("granitv","Granodiorit"),
           ("sangis","Gabbro"), ("kalkstenr","Kalksten r"), ("kalkstenv","Kalksten g")]

def get(field, j, side, series):
    arr = getattr(er_l, field)[j]
    arr2 = arr.reshape(arr.shape[0], -1) if arr.ndim > 1 else arr.reshape(arr.shape[0],1)
    # side dim is axis0; need to know series layout: for shapes (side,rep,series) flattened as rep*series varies
    return arr2[side]

# Instead directly index the 4D/3D array properly
for field, pretty in mapping:
    arr = getattr(er_l, field)  # shape (4, 2, rep, series) or (4,2,series) if rep squeezed
    print(f"--- {pretty} shape={arr.shape} ---")
    for j, lbl in enumerate(flabels):
        for side in range(2):
            sub = arr[j, side]
            sub = np.atleast_1d(sub)
            if sub.ndim == 1 and sub.shape[0] == 3:
                # (series,) -- rep was squeezed (1 rep)
                v6, v7, v8 = sub[0], sub[1], sub[2]
            else:
                # (rep, series)
                def mean_nonzero(col):
                    col = col[col != 0]
                    return np.mean(col) if col.size else 0
                v6 = mean_nonzero(sub[:,0]) if sub.shape[-1] >= 1 else 0
                v7 = mean_nonzero(sub[:,1]) if sub.shape[-1] >= 2 else 0
                v8 = mean_nonzero(sub[:,2]) if sub.shape[-1] >= 3 else 0
            r6, r7 = v6.real, v7.real
            reldiff = 100*(r7-r6)/r6 if r6 != 0 else float('nan')
            print(f"  {lbl} side{side+1}: er'_T6={r6:.3f} er'_T7={r7:.3f} reldiff={reldiff:+.2f}%  er'_T8={v8.real if v8!=0 else float('nan'):.3f}")
    print()
