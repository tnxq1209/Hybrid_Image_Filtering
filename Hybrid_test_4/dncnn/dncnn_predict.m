function z_refined = dncnn_predict(dlnet, z_bm, patchSize, step)
% dncnn_predict - patch-wise prediction using dlnet (residual learning)
% dlnet: trained dlnetwork (predicts residual r)
% z_bm: BM3D denoised log image
% patchSize: patch size used for training (e.g., 64)
% step: stride/overlap (e.g., 32)

if nargin < 4, step = patchSize; end

[H, W] = size(z_bm);
z_refined = zeros(H,W);
weight = zeros(H,W);

for r = 1:step:(H-patchSize+1)
    for c = 1:step:(W-patchSize+1)
        patch = z_bm(r:r+patchSize-1, c:c+patchSize-1);
        dlPatch = dlarray(single(reshape(patch, patchSize, patchSize,1,1)), 'SSCB');
        if canUseGPU, dlPatch = gpuArray(dlPatch); end
        r_out = predict(dlnet, dlPatch); % residual
        r_out = gather(extractdata(r_out));
        refinedPatch = patch + squeeze(r_out);
        z_refined(r:r+patchSize-1, c:c+patchSize-1) = z_refined(r:r+patchSize-1, c:c+patchSize-1) + refinedPatch;
        weight(r:r+patchSize-1, c:c+patchSize-1) = weight(r:r+patchSize-1, c:c+patchSize-1) + 1;
    end
end

% handle right and bottom edges by tiling final patches
% right column
for r = 1:step:(H-patchSize+1)
    c = W - patchSize + 1;
    patch = z_bm(r:r+patchSize-1, c:c+patchSize-1);
    dlPatch = dlarray(single(reshape(patch, patchSize, patchSize,1,1)), 'SSCB');
    if canUseGPU, dlPatch = gpuArray(dlPatch); end
    r_out = predict(dlnet, dlPatch); r_out = gather(extractdata(r_out));
    refinedPatch = patch + squeeze(r_out);
    z_refined(r:r+patchSize-1, c:c+patchSize-1) = z_refined(r:r+patchSize-1, c:c+patchSize-1) + refinedPatch;
    weight(r:r+patchSize-1, c:c+patchSize-1) = weight(r:r+patchSize-1, c:c+patchSize-1) + 1;
end
% bottom rows
for c = 1:step:(W-patchSize+1)
    r = H - patchSize + 1;
    patch = z_bm(r:r+patchSize-1, c:c+patchSize-1);
    dlPatch = dlarray(single(reshape(patch, patchSize, patchSize,1,1)), 'SSCB');
    if canUseGPU, dlPatch = gpuArray(dlPatch); end
    r_out = predict(dlnet, dlPatch); r_out = gather(extractdata(r_out));
    refinedPatch = patch + squeeze(r_out);
    z_refined(r:r+patchSize-1, c:c+patchSize-1) = z_refined(r:r+patchSize-1, c:c+patchSize-1) + refinedPatch;
    weight(r:r+patchSize-1, c:c+patchSize-1) = weight(r:r+patchSize-1, c:c+patchSize-1) + 1;
end
% bottom-right corner
r = H - patchSize + 1; c = W - patchSize + 1;
patch = z_bm(r:r+patchSize-1, c:c+patchSize-1);
dlPatch = dlarray(single(reshape(patch, patchSize, patchSize,1,1)), 'SSCB');
if canUseGPU, dlPatch = gpuArray(dlPatch); end
r_out = predict(dlnet, dlPatch); r_out = gather(extractdata(r_out));
refinedPatch = patch + squeeze(r_out);
z_refined(r:r+patchSize-1, c:c+patchSize-1) = z_refined(r:r+patchSize-1, c:c+patchSize-1) + refinedPatch;
weight(r:r+patchSize-1, c:c+patchSize-1) = weight(r:r+patchSize-1, c:c+patchSize-1) + 1;

% normalize by weight
weight(weight==0) = 1;
z_refined = z_refined ./ weight;
end
