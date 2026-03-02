% train_dncnn_hybridB.m
% Train DnCNN residual network for HybridB
clear; close all; clc; rng(0);

data_dir = './data/';
input_mat = fullfile(data_dir,'train_inputs.mat');   % variable: input_patches (H x W x N) - BM3D log patches
target_mat = fullfile(data_dir,'train_targets.mat'); % variable: target_patches (H x W x N) - clean log patches

if ~exist(input_mat,'file') || ~exist(target_mat,'file')
    error('Training data not found. Run create_dataset.m or prepare train_inputs.mat & train_targets.mat in ./data/');
end
S1 = load(input_mat, 'input_patches'); X = S1.input_patches;
S2 = load(target_mat, 'target_patches'); Y = S2.target_patches;

% Parameters
patchSize = size(X,1);
batchSize = 16;
numEpochs = 40;
learningRate = 1e-3;
depth = 17; numFilters = 64;

% Split train/val
N = size(X,3);
idx = randperm(N);
numVal = max( round(0.05*N), 1 );
valIdx = idx(1:numVal);
trainIdx = idx(numVal+1:end);

XTrain = X(:,:,trainIdx);
YTrain = Y(:,:,trainIdx);
XVal = X(:,:,valIdx);
YVal = Y(:,:,valIdx);

% Create model
dlnet = dncnn_model(patchSize, depth, numFilters);

% Training variables
trailingAvg = []; trailingAvgSq = [];
iteration = 0;
numIterPerEpoch = floor(size(XTrain,3)/batchSize);

% Loss weights
alpha_mse = 1.0; alpha_edge = 0.05;

% Training loop
fprintf('Training DnCNN: epochs=%d, iterations per epoch=%d\n', numEpochs, numIterPerEpoch);
for epoch = 1:numEpochs
    perm = randperm(size(XTrain,3));
    epochLoss = 0;
    for it = 1:numIterPerEpoch
        iteration = iteration + 1;
        bidx = perm((it-1)*batchSize + (1:batchSize));
        xBatch = single(XTrain(:,:,bidx));
        yBatch = single(YTrain(:,:,bidx));
        dlX = dlarray(reshape(xBatch, patchSize, patchSize,1,[]), 'SSCB');
        dlY = dlarray(reshape(yBatch, patchSize, patchSize,1,[]), 'SSCB');

        % Move to GPU if available
        if canUseGPU
            dlX = gpuArray(dlX); dlY = gpuArray(dlY);
        end

        [gradients, lossVal] = dlfeval(@modelGradients, dlnet, dlX, dlY, alpha_mse, alpha_edge);
        epochLoss = epochLoss + double(gather(extractdata(lossVal)));

        % Adam update
        [dlnet, trailingAvg, trailingAvgSq] = adamupdate(dlnet, gradients, trailingAvg, trailingAvgSq, iteration, learningRate);
    end

    % Validation compute small PSNR average
    valPSNR = 0;
    for v = 1:size(XVal,3)
        xv = single(XVal(:,:,v)); yv = single(YVal(:,:,v));
        dlXv = dlarray(reshape(xv, patchSize, patchSize,1,1),'SSCB');
        if canUseGPU, dlXv = gpuArray(dlXv); end
        dlOut = predict(dlnet, dlXv);
        pred = gather(extractdata(dlOut));
        pred = squeeze(pred);
        mseVal = mean((pred(:) - yv(:)).^2);
        valPSNR = valPSNR + 10*log10(1 / (mseVal + 1e-12));
    end
    valPSNR = valPSNR / size(XVal,3);

    fprintf('Epoch %d/%d - loss %.4e - valPSNR %.2f dB\n', epoch, numEpochs, epochLoss/numIterPerEpoch, valPSNR);

    if mod(epoch,15)==0
        learningRate = learningRate * 0.5;
        fprintf('Decayed LR to %.3e\n', learningRate);
    end
end

% Save model
save('dncnn_hybridB.mat', 'dlnet', 'patchSize', '-v7.3');
fprintf('Training finished. Saved model to dncnn_hybridB.mat\n');

% Nested helper: gradients and loss (residual learning)
function [gradients, loss] = modelGradients(dlnet, dlX, dlY, alpha_mse, alpha_edge)
    % Predict residual r: network output r, refined = dlX + r
    r = forward(dlnet, dlX);
    pred = dlX + r;
    lossMSE = mean((pred - dlY).^2,'all');

    % edge loss (simple finite differences)
    pred_x = pred(:,:, :, 1:end-1);
    pred_y = pred(:, 1:end-1, :, 1);
    target_x = dlY(:,:, :, 1:end-1);
    target_y = dlY(:, 1:end-1, :, 1);
    edgeLoss = mean(abs(pred_x - target_x),'all') + mean(abs(pred_y - target_y),'all');

    loss = alpha_mse*lossMSE + alpha_edge*edgeLoss;
    gradients = dlgradient(loss, dlnet.Learnables);
end
