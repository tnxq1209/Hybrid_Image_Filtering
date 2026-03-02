function train_dncnn_speckle()

clc; clear; close all;
rng(0);

%% ===================== LOAD DATA =====================
load speckle_train_inputs.mat   % variable: inputs
load speckle_train_targets.mat  % variable: targets

X = inputs;        % log-noisy or BM3D-log input patches
Y = targets;       % clean-log or BM3D-refined targets

patchSize = size(X,1);
numEpochs = 40;
batchSize = 16;        % Smaller batch size recommended for CPU
learnRate = 1e-3;

%% ===================== CREATE MODEL ==================
net = dncnn_speckle_model();

%% ===================== OPTIMIZER INIT =================
avgGrad = [];
avgGradSq = [];
iteration = 0;

numPatches = size(X,3);
numItersPerEpoch = floor(numPatches / batchSize);

fprintf('Training DnCNN on CPU only...\n');

%% ===================== TRAINING LOOP ==================
for epoch = 1:numEpochs
    idx = randperm(numPatches);
    epochLoss = 0;

    for i = 1:numItersPerEpoch
        iteration = iteration + 1;

        batchIdx = idx((i-1)*batchSize + (1:batchSize));

        XBatch = X(:,:,batchIdx);
        YBatch = Y(:,:,batchIdx);

        % Convert to dlarray (CPU ONLY)
        dlX = dlarray(single(reshape(XBatch, patchSize, patchSize, 1, [])), 'SSCB');
        dlY = dlarray(single(reshape(YBatch, patchSize, patchSize, 1, [])), 'SSCB');

        % Evaluate loss & gradients
        [gradients, loss] = dlfeval(@modelGradients, net, dlX, dlY);

        % Adam update (CPU)
        [net, avgGrad, avgGradSq] = adamupdate(net, gradients, ...
            avgGrad, avgGradSq, iteration, learnRate);

        epochLoss = epochLoss + double(gather(extractdata(loss)));
    end

    fprintf('Epoch %d / %d  |  Loss = %.6f\n', ...
        epoch, numEpochs, epochLoss/numItersPerEpoch);
end

%% ===================== SAVE MODEL =====================
save dncnn_speckle_CPU.mat net
disp('CPU-trained DnCNN model saved as dncnn_speckle_CPU.mat');

end

%% ===================== LOSS FUNCTION ==================
function [gradients, loss] = modelGradients(net, dlX, dlY)

% Residual learning
residual = forward(net, dlX);
predicted = dlX - residual;

loss = mse(predicted, dlY);

gradients = dlgradient(loss, net.Learnables);
end
