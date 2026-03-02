from bm3d import bm3d

def bm3d_log_domain(noisy, sigma, profile="np", sigma_scale=1.0):
    noisy = noisy.squeeze()
    sigma_eff = sigma * sigma_scale
    denoised_log = bm3d(
        noisy,
        sigma_psd=sigma_eff,
        profile=profile
    )
    return denoised_log
