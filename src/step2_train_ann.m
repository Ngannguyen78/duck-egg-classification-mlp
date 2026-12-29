clc; clear; close all;
load('data_trung.mat');

[trainInd, valInd, testInd, trainEggs, valEggs, testEggs] = splitByEgg(eggID, classLabel, 42);

% Chuan hoa mapminmax CHI tren tap Train
[P_train_n, ps] = mapminmax(P(:, trainInd));
P_norm = zeros(size(P));
P_norm(:, trainInd) = P_train_n;
P_norm(:, valInd)   = mapminmax('apply', P(:, valInd), ps);
P_norm(:, testInd)  = mapminmax('apply', P(:, testInd), ps);

hiddenLayerSize = 5;
trainFcn = 'trainlm';

rng(42);
net = patternnet(hiddenLayerSize, trainFcn);
net.inputs{1}.processFcns  = {};
net.outputs{2}.processFcns = {};
net.layers{1}.transferFcn  = 'tansig';
net.performFcn = 'mse';

net.divideFcn = 'divideind';
net.divideParam.trainInd = trainInd;
net.divideParam.valInd   = valInd;
net.divideParam.testInd  = testInd;
net.trainParam.epochs    = 1000;

[net, tr] = train(net, P_norm, T);

% Danh gia tren tap Test
testInputs  = P_norm(:, testInd);
testTargets = T(:, testInd);
testOutputs = net(testInputs);

[maxProb, predIdx] = max(testOutputs, [], 1);
trueIdx = vec2ind(testTargets);
fprintf('Test Acc: %.2f%% (%d/%d) | Do tin cay: %.2f%% - %.2f%%\n', ...
    100*mean(predIdx==trueIdx), sum(predIdx==trueIdx), numel(trueIdx), ...
    min(maxProb)*100, max(maxProb)*100);

wrong = find(predIdx ~= trueIdx);
for w = wrong
    orig = testInd(w);
    fprintf('  SAI: %s | Egg=%s | That=%d | Doan=%d (%.2f%%)\n', ...
        filePaths(orig), eggID(orig), trueIdx(w), predIdx(w), maxProb(w)*100);
end

figure; plotperform(tr);
figure; plotconfusion(testTargets, testOutputs, 'Tap Kiem Tra (Test)');

save('trained_egg_ann.mat', 'net', 'ps', 'trainInd', 'valInd', 'testInd', ...
    'trainEggs', 'valEggs', 'testEggs');
fprintf('DA LUU trained_egg_ann.mat (kem ps va chi so chia theo qua trung).\n');