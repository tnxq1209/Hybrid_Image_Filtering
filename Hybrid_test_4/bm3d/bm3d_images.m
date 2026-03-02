clc; clear; close all;

%% ================= IMAGE FOLDER =================
imgFolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\images\test';
outFolder = fullfile(imgFolder,'BM3D_Output');
if ~exist(outFolder,'dir'), mkdir(outFolder); end

%% ================= LOAD IMAGES ==================
imgFiles = dir(fullfile(imgFolder,'*.jpg'));
imgFiles = [imgFiles; dir(fullfile(imgFolder,'*.png'))];

sigma = 0.02;       % BM3D noise parameter
speckle_var = 0.04;

for i = 1:length(imgFiles)

    imgPath = fullfile(imgFolder,imgFiles(i).name);
    img = im2double(imread(imgPath));
    if size(img,3)==3, img = rgb2gray(img); end

    % --- Speckle noise ---
    noisy = img .* (1 + sqrt(speckle_var)*randn(size(img)));

    % --- BM3D ---
    try
        denoised = BM3D(noisy,sigma);
    catch
        denoised = imnlmfilt(noisy);
    end

    % --- Display ---
    figure('Name',imgFiles(i).name,'NumberTitle','off');
    subplot(1,3,1), imshow(img,[]), title('Original');
    subplot(1,3,2), imshow(noisy,[]), title('Noisy');
    subplot(1,3,3), imshow(denoised,[]), title('BM3D Output');

    % --- Save combined image ---
    combined = cat(2,img,noisy,denoised);
    imwrite(mat2gray(combined), ...
        fullfile(outFolder,['BM3D_' imgFiles(i).name]));

end

disp('✅ BM3D images displayed and saved');
