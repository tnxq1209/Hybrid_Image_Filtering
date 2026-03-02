`clc; clear; close all;

%% ================= USER SETTINGS =================
inputFolder  = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\images\image_inuse';
outputFolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\bm3d';

sigma = 0.02;     % BM3D noise parameter (tune if needed)

%% ================= CREATE OUTPUT FOLDER =================
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

%% ================= READ IMAGES FROM FOLDER =================
imageFiles = dir(fullfile(inputFolder, '*.*'));

validExt = {'.jpg', '.png', '.tif', '.bmp', '.jpeg'};

fprintf('Found %d files in folder.\n', numel(imageFiles));

%% ================= PROCESS EACH IMAGE =================
for i = 1:length(imageFiles)

    [~, name, ext] = fileparts(imageFiles(i).name);

    if ~ismember(lower(ext), validExt)
        continue;
    end

    fprintf('Processing: %s\n', imageFiles(i).name);

    % Read image
    imgPath = fullfile(inputFolder, imageFiles(i).name);
    img = im2double(imread(imgPath));

    % Convert to grayscale if needed
    if size(img,3) == 3
        img = rgb2gray(img);
    end

    % --------- Homomorphic Transform (optional but recommended) ---------
    log_img = log(1 + img);

    % --------- BM3D Denoising ---------
    try
        [~, denoised] = BM3D(log_img, sigma);
    catch
        warning('BM3D not found or failed. Using NLM fallback.');
        denoised = imnlmfilt(log_img);
    end

    % --------- Inverse Homomorphic ---------
    final_img = exp(denoised) - 1;

    % Normalize before saving
    final_img = mat2gray(final_img);

    % Save result
    outPath = fullfile(outputFolder, [name '_bm3d.png']);
    imwrite(final_img, outPath);

end

fprintf('\n✅ BM3D processing completed.\n');
