function [Population, Wnew] = AdaptWeights(Population, W, Z, Znad, Archive, Problem)
% Adapt weight vectors by removing empty-neighborhood weights and
% adding new ones using cone-based generation.

    [N, M] = size(W);
    archObjs = Archive.objs;

    if size(archObjs, 1) < 2
        Wnew = W;
        return;
    end

    % Normalize archive
    normRange = max(Znad - Z, 1e-10);
    normArch = (archObjs - Z) ./ normRange;

    % Compute angles between weights and archive solutions
    Wnorm = W ./ sqrt(sum(W.^2, 2));
    archNorm = normArch ./ sqrt(sum(normArch.^2, 2));

    cosMat = Wnorm * archNorm';
    cosMat = min(max(cosMat, -1), 1);
    angleMat = acos(cosMat);

    % Find closest archive solution to each weight
    minAngles = min(angleMat, [], 2);
    thetaC = median(minAngles);

    % Identify weights with empty neighborhoods (large min angle)
    emptyIdx = find(minAngles > 2 * thetaC);

    % Identify promising archive solutions
    minAnglesArch = min(angleMat, [], 1)';
    promisingIdx = find(minAnglesArch > thetaC);

    if isempty(promisingIdx) || length(emptyIdx) < 0.05 * N
        Wnew = W;
        return;
    end

    nRemove = min(length(emptyIdx), max(1, floor(N / 4)));
    nAdd = min(nRemove, length(promisingIdx));

    % Sort by how empty they are
    [~, sortIdx] = sort(minAngles(emptyIdx), 'descend');
    removeIdx = emptyIdx(sortIdx(1:nRemove));

    % Sort promising by how isolated they are
    [~, promSort] = sort(minAnglesArch(promisingIdx), 'descend');
    promIdx = promisingIdx(promSort(1:nAdd));

    % Generate new weights using cone method
    newW = zeros(nAdd, M);
    for i = 1 : nAdd
        % Compute inverse direction from promising archive solution
        invDir = 1 ./ (normArch(promIdx(i), :) + 1e-10);
        wDir = invDir / sum(invDir);

        % Add random perturbation within cone
        coneAngle = pi / 6;
        randDir = randn(1, M);
        randDir = randDir / norm(randDir);

        axis = wDir / norm(wDir);
        proj = dot(randDir, axis);
        tangent = randDir - proj * axis;
        tnorm = norm(tangent);
        if tnorm > 1e-10
            tangent = tangent / tnorm;
        else
            tangent = zeros(1, M);
            tangent(1) = 1;
        end

        theta = rand * coneAngle;
        phi = rand * 2 * pi;
        pert = cos(theta) * axis + sin(theta) * cos(phi) * tangent;

        wNew = wDir + 0.1 * pert * rand;
        wNew = abs(wNew) + 1e-6;
        wNew = wNew / sum(wNew);

        newW(i, :) = wNew;
    end

    % Remove empty weights and add new ones
    keepIdx = setdiff(1:N, removeIdx);
    Wnew = [W(keepIdx, :); newW];

    % Ensure correct population size
    if size(Wnew, 1) < N
        while size(Wnew, 1) < N
            extra = Wnew(randi(size(Wnew, 1)), :);
            wPert = extra .* (0.9 + 0.2 * rand(1, M));
            wPert = abs(wPert) + 1e-6;
            wPert = wPert / sum(wPert);
            Wnew = [Wnew; wPert];
        end
    elseif size(Wnew, 1) > N
        Wnew = Wnew(1:N, :);
    end

    % Update population to match new weights
    % Associate each population member with closest new weight
    oldObjs = Population.objs;
    oldDecs = Population.decs;
    normOld = (oldObjs - Z) ./ normRange;

    WnormNew = Wnew ./ sqrt(sum(Wnew.^2, 2));
    archNormOld = normOld ./ sqrt(sum(normOld.^2, 2));

    cosMatNew = archNormOld * WnormNew';
    cosMatNew = min(max(cosMatNew, -1), 1);
    angleMatNew = acos(cosMatNew);

    [~, assign] = min(angleMatNew, [], 2);

    newPop = [];
    for i = 1 : N
        memberIdx = find(assign == i);
        if ~isempty(memberIdx)
            [~, best] = min(max(abs(normOld(memberIdx, :)) .* Wnew(i, :), [], 2));
            newPop = [newPop, Population(memberIdx(best))];
        else
            newPop = [newPop, Population(randi(N))];
        end
    end
    Population = newPop;
end
