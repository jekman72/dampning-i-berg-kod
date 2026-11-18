Synthetic uncertainty example for rock attenuation
=================================================

Files
-----
attenuation_model.py
    Shared Debye and propagation-loss functions.

synthetic_material_uncertainty.py
    Monte Carlo propagation from fictitious Debye + conductivity parameters
    to attenuation in dB/m.

synthetic_parallel_plate_uncertainty_v5.py
    Example of the complete fixture-level chain:
    C,G,d,D -> eps_r', sigma_eff -> gamma -> dB/m.
    Latest version (v5); earlier v1-v4 iterations and their intermediate
    outputs were removed from this repository as superseded, see git log
    if the history is needed.

How to run
----------
Create a Python environment with:

    pip install numpy pandas matplotlib

Then in this folder:

    python synthetic_material_uncertainty.py
    python synthetic_parallel_plate_uncertainty_v5.py

For the experimental analysis (chapter 6, real measurement data), see
experiment/README_experiment.txt.

Important
---------
All numerical values are fictitious and are only intended to demonstrate
methodology. Replace them later with:
  - measured sample dimensions,
  - real instrument specifications or empirically estimated uncertainties,
  - measured C/G or S-parameters,
  - material parameters extracted from the chosen fixture.

The parallel-plate script intentionally reconstructs an effective loss
conductivity sigma_eff instead of claiming that a single C/G measurement
can uniquely separate dielectric loss eps_r'' and DC conductivity sigma.
