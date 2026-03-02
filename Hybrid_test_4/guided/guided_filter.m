function q = guided_filter(I, P, r, eps)
% guided_filter - He et al. guided filter
% I - guidance image (grayscale double)
% P - input image to filter (grayscale double)
% r - radius (e.g., 8)
% eps - regularization (e.g., 1e-4)

if nargin < 3, r = 8; end
if nargin < 4, eps = 1e-4; end

[hei, wid] = size(I);
N = box_filter(ones(hei, wid), r);

mean_I = box_filter(I, r) ./ N;
mean_P = box_filter(P, r) ./ N;
mean_IP = box_filter(I .* P, r) ./ N;
cov_IP = mean_IP - mean_I .* mean_P;

mean_II = box_filter(I .* I, r) ./ N;
var_I = mean_II - mean_I .* mean_I;

a = cov_IP ./ (var_I + eps);
b = mean_P - a .* mean_I;

mean_a = box_filter(a, r) ./ N;
mean_b = box_filter(b, r) ./ N;

q = mean_a .* I + mean_b;
end
