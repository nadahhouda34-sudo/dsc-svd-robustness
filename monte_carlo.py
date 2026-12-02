"""Monte-Carlo robustness study of sSVD (step 6).

Planned contents:
    run_condition(snr, p, dt, rng)  -> estimates for N_REALIZATIONS draws
    run_study()                     -> relative bias (%) and CV (%) of
                                       CBF, CBV, MTT for every (SNR, P, Δt),
                                       saved to results/
"""
