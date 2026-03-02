function dlnet = dncnn_model(patchSize, depth, numFilters)
% dncnn_model - constructs a DnCNN-like dlnetwork for residual prediction
% patchSize: scalar (e.g., 64)
% depth: number of conv layers (default 17)
% numFilters: channels in hidden layers (default 64)
if nargin < 2, depth = 17; end
if nargin < 3, numFilters = 64; end

inputSize = [patchSize patchSize 1];
layers = [
    imageInputLayer(inputSize,'Normalization','none','Name','input')
    convolution2dLayer(3,numFilters,'Padding','same','Name','conv1')
    reluLayer('Name','relu1')];

for i = 1:(depth-2)
    layers = [layers
        convolution2dLayer(3,numFilters,'Padding','same','BiasL2Factor',0,'Name',sprintf('conv%d',i+1))
        batchNormalizationLayer('Name',sprintf('bn%d',i))
        reluLayer('Name',sprintf('relu%d',i+1))];
end

layers = [layers
    convolution2dLayer(3,1,'Padding','same','Name','convLast')];

lgraph = layerGraph(layers);
dlnet = dlnetwork(lgraph);
end
