function generate_speckle_dataset()

folder = 'images/';        % Put clean images here
files = dir(fullfile(folder,'*.jpg'));

patchSize = 64;
numPatchesPerImage = 200;

inputs = [];
targets = [];

for i = 1:length(files)

    img = im2double(imread(fullfile(folder,files(i).name)));
    if size(img,3)==3
        img = rgb2gray(img);
    end

    % --- Generate strong speckle ---
    var = 0.04;                    % change this as needed
    noisy = img .* (1 + sqrt(var)*randn(size(img)));

    % --- Log transform (turns multiplicative into additive) ---
    log_clean = log(1 + img);
    log_noisy = log(1 + noisy);

    % --- BM3D to produce target for DnCNN ---
    try
        [~, bm3d_denoised] = BM3D(log_noisy, 0.02);
    catch
        bm3d_denoised = imnlmfilt(log_noisy);
    end

    % --- Extract patches ---
    for p = 1:numPatchesPerImage
        r = randi(size(img,1)-patchSize);
        c = randi(size(img,2)-patchSize);

        patch_noisy = log_noisy(r:r+patchSize-1, c:c+patchSize-1);
        patch_clean = bm3d_denoised(r:r+patchSize-1, c:c+patchSize-1);

        inputs  = cat(3, inputs, patch_noisy);
        targets = cat(3, targets, patch_clean);
    end

end

save('speckle_train_inputs.mat','inputs','-v7.3');
save('speckle_train_targets.mat','targets','-v7.3');

disp('Dataset created successfully.');
end
