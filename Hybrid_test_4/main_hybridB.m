% main_hybridB.m
% Main script for Hybrid Filter B:
% Homomorphic (log) -> BM3D -> DnCNN residual refine -> Guided filter final
% Uses same image path as your previous main.

clear; close all; clc;
rng(0);

% ---------------- Parameters ----------------
img_path = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\images\h60.jpg';
eps_log = 1e-6;
patchSize = 64;    % DnCNN patch size (must match model's training size)
patchStep = 32;    % overlap
guided_r = 8;
guided_eps = 1e-4;

% ---------------- Load image ----------------
if ~exist(img_path,'file')
    error('Image not found at path:\n%s\nUpdate img_path or place image at this path.', img_path);
end
I = im2double(imread(img_path));
if size(I,3)==3
    I = rgb2gray(I);
end

% Optionally add speckle noise for demo (comment out if you have real noisy image)
speckle_variance = 0.04;     % You can change this
noisy = I .* (1 + sqrt(speckle_variance) * randn(size(I)));

% ---------------- Homomorphic transform ----------------
[z, eps_log] = homomorphic_transform(noisy);

% ---------------- Estimate noise in log-domain ----------------
sigma_z = estimate_sigma_mad(z);
fprintf('Estimated sigma in log-domain: %.5f\n', sigma_z);

% ---------------- BM3D denoise in log-domain ----------------
z_bm = bm3d_filter(z, sigma_z);

% ---------------- Load DnCNN model (trained) ----------------
model_file = fullfile(pwd, 'dncnn_hybridB.mat');
useCNN = false;
if exist(model_file,'file')
    s = load(model_file,'dlnet','patchSize'); % training script should save patchSize too
    if isfield(s,'dlnet')
        dlnet = s.dlnet;
        if isfield(s,'patchSize'), patchSize = s.patchSize; end
        useCNN = true;
        fprintf('Loaded trained DnCNN model from %s (patchSize=%d)\n', model_file, patchSize);
    end
else
    warning('Trained DnCNN model not found (%s). Running BM3D-only pipeline. To enable CNN refine, run train_dncnn_hybridB.m', model_file);
end

% ---------------- DnCNN refine (residual) ----------------
if useCNN
    % Predict refined log image (patchwise)
    z_refined = dncnn_predict(dlnet, z_bm, patchSize, patchStep);
else
    z_refined = z_bm;
end

% ---------------- Exponentiate (inverse homomorphic) ----------------
x_hat = exp(z_refined);

% ---------------- Guided filter final polish ----------------
x_hat_guided = guided_filter(noisy, x_hat, guided_r, guided_eps);

% ---------------- Display & save ----------------
figure('Name','Hybrid B - Results','Position',[100 100 1200 420]);
subplot(1,4,1); imshow(I,[]); title('Original (reference)');
subplot(1,4,2); imshow(noisy,[]); title('Input (noisy)');
subplot(1,4,3); imshow(x_hat,[]); title('After BM3D + DnCNN (exp)');
subplot(1,4,4); imshow(x_hat_guided,[]); title('Final (guided)');

% Optional: compute PSNR/SSIM if you treat I as reference (for demo only)

psnr_noisy = psnr(noisy,I);
psnr_final = psnr(x_hat_guided,I);
ssim_final = ssim(x_hat_guided,I);
fprintf('PSNR noisy: %.2f dB | PSNR final: %.2f dB | SSIM final: %.4f\n', psnr_noisy, psnr_final, ssim_final);

% Save result
out_path = fullfile(fileparts(img_path),'hybridB_result.png');
imwrite(mat2gray(x_hat_guided), out_path);
fprintf('Saved HybridB result to: %s\n', out_path);