function net = dncnn_speckle_model()

% --------------------------
% DnCNN for Speckle Noise
% 1 input layer
% 1 conv + relu
% 15 conv + BN + relu
% 1 final conv
% --------------------------

lgraph = layerGraph();

% ===== Input =====
lgraph = addLayers(lgraph, imageInputLayer([64 64 1], ...
    "Normalization","none","Name","input"));

% ===== First Conv + ReLU =====
lgraph = addLayers(lgraph, [
    convolution2dLayer(3,64,"Padding","same","Name","conv1")
    reluLayer("Name","relu1")
]);

% Connect input → conv1
lgraph = connectLayers(lgraph, "input", "conv1");

% ===== 15 Middle Blocks =====
numBlocks = 15;
prev = "relu1";

for i = 1:numBlocks
    convName = sprintf("conv%d", i+1);
    bnName   = sprintf("bn%d", i+1);
    reluName = sprintf("relu%d", i+1);

    block = [
        convolution2dLayer(3,64,"Padding","same", ...
            "BiasLearnRateFactor",0,"Name",convName)
        batchNormalizationLayer("Name",bnName)
        reluLayer("Name",reluName)
    ];

    lgraph = addLayers(lgraph, block);
    lgraph = connectLayers(lgraph, prev, convName);

    prev = reluName;
end

% ===== Final Conv Layer =====
lgraph = addLayers(lgraph, convolution2dLayer(3,1,"Padding","same","Name","convLast"));

lgraph = connectLayers(lgraph, prev, "convLast");

% Convert to dlnetwork
net = dlnetwork(lgraph);

end
