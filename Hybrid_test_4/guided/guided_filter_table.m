clc; clear; close all;

%% ================== IMAGE FOLDER PATH ==================
% Change this path as per your system
imgFolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\images\image_inuse';
outfolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\guided';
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

%% ================== GUIDED FILTER PARAMETERS ===========
radius = 5;           % Window radius
epsilon = 0.01;       % Regularization parameter

%% ================== PROCESS EACH IMAGE =================
for i = 1:numImages

    fprintf('Processing image %d / %d: %s\n', i, numImages, imgFiles(i).name);

    % ---- Read image ----
    imgPath = fullfile(imgFolder, imgFiles(i).name);
    img = im2double(imread(imgPath));

    if size(img,3) == 3
        img = rgb2gray(img);
    end

    % ---- Add speckle noise (optional) ----
    speckle_var = 0.04;
    noisy = img .* (1 + sqrt(speckle_var)*randn(size(img)));

    % ---- Guided Filter ----
    % Using noisy image as both guide and input
    guided_out = imguidedfilter(noisy, ...
        'NeighborhoodSize', [radius radius], ...
        'DegreeOfSmoothing', epsilon);

    % ---- Metrics ----
    ssim_val = ssim(guided_out, img);
    cp_val   = corr2(guided_out, img);

    % ---- Store results ----
    ImageName(i)  = imgFiles(i).name;
    SSIM_Value(i) = ssim_val;
    CP_Value(i)   = cp_val;
end

%% ================== CREATE TABLE =======================
resultsTable = table(ImageName, SSIM_Value, CP_Value, ...
    'VariableNames', {'Image_Name', 'SSIM', 'Correlation_Parameter'});

%% ================== WRITE TO EXCEL =====================
excelFile = fullfile(outfolder, 'GuidedFilter_Results.xlsx');
writetable(resultsTable, excelFile);

fprintf('\n✅ Guided Filter results saved to:\n%s\n', excelFile);

%% ================== DISPLAY RESULTS ====================
disp(resultsTable);
