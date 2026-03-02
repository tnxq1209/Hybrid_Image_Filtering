clc; clear; close all;

imgFolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\images\test';
outFolder = fullfile(imgFolder,'Guided_Output');
if ~exist(outFolder,'dir'), mkdir(outFolder); end

imgFiles = dir(fullfile(imgFolder,'*.jpg'));
imgFiles = [imgFiles; dir(fullfile(imgFolder,'*.png'))];

radius = 5;
epsilon = 0.01;
speckle_var = 0.04;

for i = 1:length(imgFiles)

    img = im2double(imread(fullfile(imgFolder,imgFiles(i).name)));
    if size(img,3)==3, img = rgb2gray(img); end

    noisy = img .* (1 + sqrt(speckle_var)*randn(size(img)));

    guided = imguidedfilter(noisy, ...
        'NeighborhoodSize',[radius radius], ...
        'DegreeOfSmoothing',epsilon);

    figure('Name',imgFiles(i).name,'NumberTitle','off');
    subplot(1,3,1), imshow(img,[]), title('Original');
    subplot(1,3,2), imshow(noisy,[]), title('Noisy');
    subplot(1,3,3), imshow(guided,[]), title('Guided Output');

    combined = cat(2,img,noisy,guided);
    imwrite(mat2gray(combined), ...
        fullfile(outFolder,['Guided_' imgFiles(i).name]));
end

disp('✅ Guided filter images displayed and saved');
