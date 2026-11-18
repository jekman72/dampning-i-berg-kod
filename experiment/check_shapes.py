import scipy.io as sio
import numpy as np

d = sio.loadmat('/Users/jekman/Downloads/sten-2/D.mat', squeeze_me=True, struct_as_record=False)
D = d['D']

samples = ['gnejs', 'granit', 'granitv', 'kalkstenr', 'kalkstenv', 'sangis']
for series in ['T6', 'T7', 'T8']:
    Dseries = getattr(D, series)
    fn = Dseries._fieldnames
    for s in samples:
        if s not in fn:
            print(f"{series}.{s}: MISSING")
            continue
        samp = getattr(Dseries, s)
        l = samp.l
        print(f"{series}.{s}.l shape = {np.shape(l)}, type={type(l)}")
