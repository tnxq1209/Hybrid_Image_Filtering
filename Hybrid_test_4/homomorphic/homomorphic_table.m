clc; clear; close all;

%% ================== IMAGE FOLDER PATH ==================
% Change this path as per your system
imgFolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\images\image_inuse';
outfolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\homomorphic';
% macOS example:
% imgFolder = '/Users/tanishq/Desktop/SRAD_and_hybrid_filtering-main/images';

%% ================== GET IMAGE FILES ====================
imgFiles = dir(fullfile(imgFolder, '*.jpg'));
imgFiles = [imgFiles; dir(fullfile(imgFolder, '*.png'))];
imgFiles = [imgFiles; dir(fullfile(imgFolder, '*.jpeg'))];

numImages = length(imgFiles);
if numImages == 0
    error('No images found in the specified folder.');
end

%% ================== RESULT STORAGE =====================
ImageName   = strings(numImages,1);
SSIM_Value  = zeros(numImages,1);
CP_Value    = zeros(numImages,1);   % Correlation Parameter

%% ================== HOMOMORPHIC PARAMETERS =============
cutoff = 30;        % Cutoff frequency (D0)
order  = 2;         % Butterworth filter order
gammaL = 0.4;       % Low-frequency gain
gammaH = 2.0;       % High-frequency gain

%% ================== PROCESS EACH IMAGE =================
for i = 1:numImages

    fprintf('Processing image %d / %d: %s\n', i, numImages, imgFiles(i).name);

    % ---- Read image ----
    imgPath = fullfile(imgFolder, imgFiles(i).name);
    img = im2double(imread(imgPath));

    if size(img,3) == 3
        img = rgb2gray(img);
    end

    % ---- Add speckle noise ----
    speckle_var = 0.04;
    noisy = img .* (1 + sqrt(speckle_var)*randn(size(img)));

    % ---- Homomorphic Filtering ----
    log_img = log(noisy + 1);

    [M,N] = size(log_img);
    u = 0:(M-1);
    v = 0:(N-1);
    idx = u > M/2; u(idx) = u(idx) - M;
    idx = v > N/2; v(idx) = v(idx) - N;
    [V,U] = meshgrid(v,u);
    D = sqrt(U.^2 + V.^2);

    H = (gammaH - gammaL) .* ...
        (1 - 1 ./ (1 + (D./cutoff).^(2*order))) + gammaL;

    F = fftshift(fft2(log_img));
    G = H .* F;
    g = real(ifft2(ifftshift(G)));

    homo_out = exp(g) - 1;
    homo_out = mat2gray(homo_out);

    % ---- Metrics ----
    ssim_val = ssim(homo_out, img);
    cp_val   = corr2(homo_out, img);

    % ---- Store results ----
    ImageName(i)  = imgFiles(i).name;
    SSIM_Value(i) = ssim_val;
    CP_Value(i)   = cp_val;
end

%% ================== CREATE TABLE =======================
resultsTable = table(ImageName, SSIM_Value, CP_Value, ...
    'VariableNames', {'Image_Name', 'SSIM', 'Correlation_Parameter'});

%% ================== WRITE TO EXCEL =====================
excelFile = fullfile(outfolder, 'HomomorphicFilter_Results.xlsx');
writetable(resultsTable, excelFile);

fprintf('\n✅ Homomorphic filter results saved to:\n%s\n', excelFile);

%% ================== DISPLAY RESULTS ====================
disp(resultsTable);
