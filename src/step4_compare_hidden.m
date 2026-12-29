clc; clear; close all;
load('data_trung.mat');

[trainInd, valInd, testInd] = splitByEgg(eggID, classLabel, 42);
[P_train_n, ps] = mapminmax(P(:, trainInd));
P_norm = zeros(size(P));
P_norm(:, trainInd) = P_train_n;
P_norm(:, valInd)   = mapminmax('apply', P(:, valInd), ps);
P_norm(:, testInd)  = mapminmax('apply', P(:, testInd), ps);

configs = { [5], [10], [20], [10 5] };
names   = { '8-5-2', '8-10-2', '8-20-2', '8-10-5-2' };

fprintf('\n%-10s | %-8s | %-6s | %-12s | %-10s\n', ...
    'Cau truc', 'Tham so', 'Epoch', 'Best Val MSE', 'Test Acc');
fprintf('--------------------------------------------------------\n');

for k = 1:numel(configs)
    rng(42);
    net_tmp = patternnet(configs{k}, 'trainlm');
    net_tmp.inputs{1}.processFcns  = {};
    net_tmp.outputs{2}.processFcns = {};
    net_tmp.performFcn = 'mse';
    for l = 1:numel(configs{k})
        net_tmp.layers{l}.transferFcn = 'tansig';
    end
    net_tmp.divideFcn = 'divideind';
    net_tmp.divideParam.trainInd = trainInd;
    net_tmp.divideParam.valInd   = valInd;
    net_tmp.divideParam.testInd  = testInd;
    net_tmp.trainParam.epochs    = 1000;
    net_tmp.trainParam.showWindow = false;

    [net_tmp, tr] = train(net_tmp, P_norm, T);
    testOutputs = net_tmp(P_norm(:, testInd));
    [~, trueIdx] = max(T(:, testInd), [], 1);
    [~, predIdx] = max(testOutputs, [], 1);
    acc = mean(trueIdx == predIdx) * 100;

    fprintf('%-10s | %-8d | %-6d | %-12.3e | %6.2f%%\n', ...
        names{k}, net_tmp.numWeightElements, tr.best_epoch, tr.best_vperf, acc);
end