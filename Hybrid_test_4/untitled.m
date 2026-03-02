net = load('dncnn_speckle.mat');
dncnn = net.net;

residual = predict(dncnn, bm3d_out);
dncnn_out = bm3d_out - residual;
