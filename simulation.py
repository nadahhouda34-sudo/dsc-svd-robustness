"""Forward model of DSC-MRI (ground truth).

Planned contents (filled in steps 1-3):
    gamma_variate_aif(t)          -> C_a(t), a.u.            (step 1)
    tissue_curve(t, cbf, mtt)     -> C_t(t), a.u.            (step 2)
    concentration_to_signal(c)    -> S(t), a.u.              (step 3)
    add_noise(s, snr, rng)        -> noisy S(t)              (step 3)
"""
