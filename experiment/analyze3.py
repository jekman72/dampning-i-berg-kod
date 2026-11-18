import numpy as np
import scipy.io as sio

d = sio.loadmat('/Users/jekman/Downloads/sten-2/Dm.mat', squeeze_me=True, struct_as_record=False)
er_h = d['er_h']
er_l = d['er_l']

freqs = [1e5, 1e6, 1e7, 1e8]
flabels = ["100 kHz", "1 MHz", "10 MHz", "100 MHz"]

arr = er_h.kalkstenv  # shape (4,2,3): freq,side,series  (rep squeezed=1)
print("kalkstenv er_h shape:", arr.shape)
for j, lbl in enumerate(flabels):
    for side in range(2):
        for ser in range(3):
            v = arr[j, side, ser]
            print(f"  {lbl} side{side+1} series{['T6','T7','T8'][ser]}: {v}")
    print()
