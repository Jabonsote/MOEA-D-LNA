function mdpVal = MDP(Population, W)
% Median Dispersion of Population - detects stagnation.

    [N, ~] = size(Population.objs);
    T = max(2, ceil(N / 10));

    Wnorm = W ./ sqrt(sum(W.^2, 2));
    dispVals = zeros(N, 1);

    for i = 1 : N
        % Find T nearest neighbors in weight space
        dists = sqrt(sum((Wnorm - Wnorm(i,:)).^2, 2));
        [~, idx] = sort(dists);
        neighbors = idx(2:T+1);

        % Mean dispersion in objective space
        localDisp = 0;
        for j = 1 : length(neighbors)
            localDisp = localDisp + norm(Population(i).obj - Population(neighbors(j)).obj);
        end
        dispVals(i) = localDisp / T;
    end

    mdpVal = median(dispVals);
end
