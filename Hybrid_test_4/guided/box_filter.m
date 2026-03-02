function imDst = box_filter(imSrc, r)
% box_filter - fast box filter (integral image)
% imSrc: HxW
% r: radius

[hei, wid] = size(imSrc);
imCum = cumsum(cumsum(imSrc,1),2);
% pad indexes
y1 = (1:hei) - r - 1; y2 = (1:hei) + r;
x1 = (1:wid) - r - 1;  x2 = (1:wid) + r;

y1(y1<0) = 0;
x1(x1<0) = 0;
y2(y2>hei) = hei;
x2(x2>wid) = wid;

imDst = zeros(hei,wid);
for i = 1:hei
    Y1 = y1(i); Y2 = y2(i);
    for j = 1:wid
        X1 = x1(j); X2 = x2(j);
        A = imCum(Y2, X2);
        B = 0; C = 0; D = 0;
        if Y1>0 && X1>0
            B = imCum(Y1, X2);
            C = imCum(Y2, X1);
            D = imCum(Y1, X1);
        elseif Y1>0
            B = imCum(Y1, X2);
        elseif X1>0
            C = imCum(Y2, X1);
        end
        imDst(i,j) = A - B - C + D;
    end
end
end
