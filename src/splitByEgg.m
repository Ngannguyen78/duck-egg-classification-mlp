function [trainInd, valInd, testInd, trainEggs, valEggs, testEggs] = splitByEgg(eggID, classLabel, seed)
if nargin < 3, seed = 42; end
rng(seed);
trainEggs = strings(0); valEggs = strings(0); testEggs = strings(0);

for c = [1, 2]
    eggs_c = unique(eggID(classLabel == c));
    eggs_c = eggs_c(randperm(numel(eggs_c)));
    n = numel(eggs_c);
    nTrain = round(0.70 * n);
    nVal   = round(0.15 * n);

    trainEggs = [trainEggs, eggs_c(1:nTrain)];
    valEggs   = [valEggs,   eggs_c(nTrain+1:nTrain+nVal)];
    testEggs  = [testEggs,  eggs_c(nTrain+nVal+1:end)];
end

assert(isempty(intersect(trainEggs, valEggs)) && ...
    isempty(intersect(trainEggs, testEggs)) && ...
    isempty(intersect(valEggs, testEggs)), 'Bi trung qua trung giua cac tap!');

trainInd = find(ismember(eggID, trainEggs));
valInd   = find(ismember(eggID, valEggs));
testInd  = find(ismember(eggID, testEggs));
end