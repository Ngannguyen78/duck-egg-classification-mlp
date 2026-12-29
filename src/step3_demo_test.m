clc; clear; close all;

load('trained_egg_ann.mat', 'net', 'ps');

testFolder = 'Test_Demo';
exts = {'.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG'};
imdsDemo = imageDatastore(testFolder, 'IncludeSubfolders', true, 'FileExtensions', exts);
testFiles = imdsDemo.Files;
testFiles = testFiles([1:6, 16:21, 7:15, 22:30]);

if isempty(testFiles)
    error('Khong tim thay anh nao trong thu muc Test_Demo!');
end

fprintf('=== KET QUA DU DOAN TREN TAP TEST_DEMO (%d anh) ===\n', numel(testFiles));
maxShow = min(12, numel(testFiles));
figure('Name', 'Demo Phan Loai Trung', 'NumberTitle', 'off');

confs = zeros(1, numel(testFiles));
for i = 1:numel(testFiles)
    imgPath = testFiles{i};
    [~, imgName, imgExt] = fileparts(imgPath);

    feat   = extractEggFeatures(imgPath);
    feat_n = mapminmax('apply', feat, ps);
    output = net(feat_n);
    [conf, idx] = max(output);
    confs(i) = conf;

    if idx == 1
        label = 'Vit Lon';
        color = 'b';
    else
        label = 'Vit Vua';
        color = 'r';
    end

    fprintf('%2d. %-25s -> Du doan: %-10s (Do tin cay: %.2f%%)\n', ...
        i, [imgName imgExt], label, conf * 100);

    if i <= maxShow
        subplot(3, 4, i);
        imshow(imread(imgPath));
        title(sprintf('%s (%.1f%%)', label, conf*100), 'Color', color, 'FontSize', 9);
    end
end

fprintf('Do tin cay Test_Demo: %.2f%% - %.2f%%\n', min(confs)*100, max(confs)*100);

function feat = extractEggFeatures(imgPath)
img = imread(imgPath);
if size(img, 3) == 1
    img = cat(3, img, img, img);
end
img = imresize(img, [250 250]);

hsv  = rgb2hsv(img);
S    = hsv(:,:,2);
V    = hsv(:,:,3);
gray = double(rgb2gray(img));

mask = (gray > 25) & ~(V > 0.80 & S < 0.25);
if sum(mask(:)) < 50
    mask = true(size(gray));
end

R = double(img(:,:,1));
G = double(img(:,:,2));
B = double(img(:,:,3));

meanR = mean(R(mask));
meanG = mean(G(mask));
meanB = mean(B(mask));
stdR  = std(R(mask), 1);
stdG  = std(G(mask), 1);
stdB  = std(B(mask), 1);
meanGray  = mean(gray(mask));
darkRatio = sum(gray(mask) < 80) / sum(mask(:));

feat = [meanR; meanG; meanB; stdR; stdG; stdB; meanGray; darkRatio];
end