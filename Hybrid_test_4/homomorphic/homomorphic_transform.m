function [z, eps_log] = homomorphic_transform(y)
% homomorphic_transform - compute log-domain image (z = log(y+eps))
% returns z and eps used
eps_log = 1e-6;
y_pos = max(y, 0);
z = log(y_pos + eps_log);
end
