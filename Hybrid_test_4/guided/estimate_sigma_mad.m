function sigma = estimate_sigma_mad(z)
% estimate_sigma_mad - robust estimation of noise sigma via MAD
% z : log-domain image
medz = median(z(:));
sigma = median(abs(z(:) - medz)) / 0.6745;
if sigma <= 0 || ~isfinite(sigma)
    sigma = 1e-3;
end
end
