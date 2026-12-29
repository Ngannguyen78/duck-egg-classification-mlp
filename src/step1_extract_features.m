clc; clear; close all;

folderLon = 'Vit_Lon';
folderVua = 'Vit_Vua';
exts = {'.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG'};

imdsLon = imageDatastore(folderLon, 'IncludeSubfolders', true, 'FileExtensions', exts);
imdsVua = imageDatastore(folderVua, 'IncludeSubfolders', true, 'FileExtensions', exts);

if isempty(imdsLon.Files) || isempty(imdsVua.Files)
    error('Khong tim thay anh! Kiem tra lai thu muc Vit_Lon va Vit_Vua.');
end

P = [];
T = [];
eggID = strings(0);
filePaths = strings(0);
classLabel = [];

% 1. Trung vit lon -> [1; 0]
for i = 1:numel(imdsLon.Files)
    fp = imdsLon.Files{i};
    P = [P, extractEggFeatures(fp)];
    T = [T, [1; 0]];
    classLabel = [classLabel, 1];
    eggID(end+1) = "VL_" + getEggGroupName(fp, folderLon);
    filePaths(end+1) = string(fp);
end

% 2. Trung vit vua -> [0; 1]
for i = 1:numel(imdsVua.Files)
    fp = imdsVua.Files{i};
    P = [P, extractEggFeatures(fp)];
    T = [T, [0; 1]];
    classLabel = [classLabel, 2];
    eggID(end+1) = "VV_" + getEggGroupName(fp, folderVua);
    filePaths(end+1) = string(fp);
end

save('data_trung.mat', 'P', 'T', 'eggID', 'filePaths', 'classLabel');
fprintf('THANH CONG! %d anh Vit Lon (%d qua), %d anh Vit Vua (%d qua).\n', ...
    numel(imdsLon.Files), numel(unique(eggID(classLabel==1))), ...
    numel(imdsVua.Files), numel(unique(eggID(classLabel==2))));

function grp = getEggGroupName(fp, rootFolder)
[parentDir, name, ~] = fileparts(fp);
[~, leaf] = fileparts(parentDir);
if strcmpi(leaf, rootFolder) || isempty(leaf)
    tok = regexp(name, '^[^_]+', 'match', 'once');
    grp = string(tok);
else
    grp = string(leaf);
end
end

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