function z_bm = bm3d_filter(z, sigma)
% bm3d_filter - wrapper for BM3D operating on z (log-domain)
% If BM3D function not available, falls back to imnlmfilt (weaker)

if nargin < 2, sigma = 0.01; end

% Try BM3D (common MATLAB ports: BM3D.m or bm3d.m). Adjust if your function name differs.
foundBM3D = exist('BM3D', 'file') == 2 || exist('bm3d', 'file') == 2;
if foundBM3D
    try
        if exist('BM3D','file') == 2
            % Some BM3D implementations expect sigma in [0,1] range as stdev
            z_bm = BM3D(z, sigma);
        else
            % python-like wrapper name bm3d
            z_bm = bm3d(z, sigma);
        end
        return;
    catch ME
        warning('BM3D call failed: %s. Falling back to imnlmfilt.', ME.message);
    end
end

% Fallback: non-local means via imnlmfilt (Image Processing Toolbox)
if exist('imnlmfilt','file') == 2
    % DegreeOfSmoothing tuned for log-domain noise
    z_bm = imnlmfilt(z, 'DegreeOfSmoothing', max(0.0001, sigma));
else
    % Last resort: gaussian smoothing
    warning('imnlmfilt not available. Using gaussian filter as last resort.');
    h = fspecial('gaussian', [5 5], 1.0);
    z_bm = imfilter(z, h, 'replicate');
end
end
