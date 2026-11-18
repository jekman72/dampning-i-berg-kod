"""
KOMMENTERAD LÄSGUIDE – attenuation_model.py

Detta är fysikbiblioteket. Du kör normalt inte filen direkt.

Funktionerna gör:
1. debye_eps_r(): Debye-parametrar -> komplex eps_r*(f)
2. propagation_constant(): eps_r*, sigma, mu -> gamma=alpha+j*beta
3. attenuation_db_per_m(): alpha [Np/m] -> dB/m
4. effective_sigma_from_eps_loss(): sammanlagd elektrisk förlust

Teckenkonvention:
eps_r* = eps_r' - j eps_r''.
"""

from __future__ import annotations
import numpy as np

# Vakuumpermittivitet [F/m].
EPS0 = 8.8541878128e-12
# Vakuumpermeabilitet [H/m].
MU0 = 4.0e-7 * np.pi


def debye_eps_r(f_hz, eps_s, eps_inf, tau_s):
    """Enpolig Debye-modell. Returnerar komplex relativ permittivitet eps_r*(f)."""
    f_hz = np.asarray(f_hz, dtype=float)
    # omega = 2*pi*f [rad/s].
    w = 2.0 * np.pi * f_hz
    return eps_inf + (eps_s - eps_inf) / (1.0 + 1j * w * tau_s)


def propagation_constant(f_hz, eps_r_complex, sigma_s_per_m, mu_r=1.0):
    """
    Complex propagation constant gamma = alpha + j beta [1/m].

    Uses:
        gamma = sqrt(j*w*mu * (sigma + j*w*eps))
    """
    f_hz = np.asarray(f_hz, dtype=float)
    eps_r_complex = np.asarray(eps_r_complex, dtype=complex)
    sigma_s_per_m = np.asarray(sigma_s_per_m, dtype=float)
    w = 2.0 * np.pi * f_hz
    mu = MU0 * mu_r
    eps = EPS0 * eps_r_complex
    # Centrala sambandet:
    # gamma = sqrt(j*omega*mu*(sigma + j*omega*epsilon))
    # Re(gamma)=alpha ger dämpningen.
    gamma = np.sqrt(1j * w * mu * (sigma_s_per_m + 1j * w * eps))
    # Choose physical branch with non-negative attenuation.
    gamma = np.where(np.real(gamma) < 0, -gamma, gamma)
    return gamma


def attenuation_db_per_m(f_hz, eps_r_complex, sigma_s_per_m, mu_r=1.0):
    gamma = propagation_constant(f_hz, eps_r_complex, sigma_s_per_m, mu_r)
    # alpha är i Np/m.
    alpha = np.real(gamma)

    # Omvandla Np/m till dB/m.
    return 8.685889638 * alpha


def effective_sigma_from_eps_loss(f_hz, eps_r_complex, sigma_dc):
    """
    Effective conductivity that gives the same total electric loss:
        sigma_eff = sigma_dc + omega*eps0*eps_r''
    where eps_r'' = -Im(eps_r_complex) for the exp(+jwt) convention.
    """
    f_hz = np.asarray(f_hz, dtype=float)
    w = 2.0 * np.pi * f_hz
    eps_r_loss = -np.imag(eps_r_complex)
    return sigma_dc + w * EPS0 * eps_r_loss
