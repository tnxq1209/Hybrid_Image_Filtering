clc; clear; close all;

imgFolder = 'C:\Users\tanis\Desktop\SRAD_and_hybrid_filtering-main\New_Filter\images\test';
outFolder = fullfile(imgFolder,'Homomorphic_Output');
if ~exist(outFolder,'dir'), mkdir(outFolder); end

imgFiles = dir(fullfile(imgFolder,'*.jpg'));
imgFiles = [imgFiles; dir(fullfile(imgFolder,'*.png'))];

cutoff = 30; order = 2;
gammaL = 0.4; gammaH = 2.0;
speckle_var = 0.04;

for i = 1:length(imgFiles)

    img = im2double(imread(fullfile(imgFolder,imgFiles(i).name)));
    if size(img,3)==3, img = rgb2gray(img); end

    noisy = img .* (1 + sqrt(speckle_var)*randn(size(img)));

    log_img = log(noisy + 1);

    [M,N] = size(log_img);
    [V,U] = meshgrid(-floor(N/2):floor(N/2)-1, ...
                     -floor(M/2):floor(M/2)-1);
    D = sqrt(U.^2 + V.^2);

    H = (gammaH-gammaL)*(1-1./(1+(D./cutoff).^(2*order))) + gammaL;

    F = fftshift(fft2(log_img));
    G = H.*F;
    g = real(ifft2(ifftshift(G)));

    homo = mat2gray(exp(g)-1);

    figure('Name',imgFiles(i).name,'NumberTitle','off');
    subplot(1,3,1), imshow(img,[]), title('Original');
    subplot(1,3,2), imshow(noisy,[]), title('Noisy');
    subplot(1,3,3), imshow(homo,[]), title('Homomorphic Output');

    combined = cat(2,img,noisy,homo);
    imwrite(combined, ...
        fullfile(outFolder,['Homo_' imgFiles(i).name]));
end

disp('✅ Homomorphic images displayed and saved');
