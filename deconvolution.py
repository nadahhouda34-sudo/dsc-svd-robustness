"""Inverse problem: from the measured signal back to CBF, CBV, MTT.

Planned contents (filled in steps 4-5):
    signal_to_delta_r2star(s, t)  -> ΔR2*(t), s^-1           (step 4)
    convolution_matrix(aif, dt)   -> A, lower-triangular Toeplitz (step 5)
    ssvd_residue(a, ct, p)        -> k(t) = CBF·R(t), s^-1   (step 5)
    perfusion_parameters(...)     -> CBF, CBV, MTT           (step 5)
"""
