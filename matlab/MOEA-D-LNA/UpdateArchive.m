function Archive = UpdateArchive(Archive, Population)
% Update external archive with non-dominated solutions.

    % Get non-dominated solutions from current population
    best = Population.best();
    if isempty(best)
        return;
    end

    if isempty(Archive)
        Archive = best;
        return;
    end

    % Combine archive and best solutions
    All = [Archive, best];

    % Keep only non-dominated solutions using fast pairwise comparison
    N = length(All);
    dominated = false(1, N);
    for i = 1 : N
        for j = 1 : N
            if i ~= j && ~dominated(i)
                if all(All(i).obj <= All(j).obj) && any(All(i).obj < All(j).obj)
                    dominated(j) = true;
                elseif all(All(j).obj <= All(i).obj) && any(All(j).obj < All(i).obj)
                    dominated(i) = true;
                end
            end
        end
    end

    Archive = All(~dominated);

    % Limit archive size if too large
    maxArch = ceil(length(Population) * 1.5);
    if length(Archive) > maxArch
        % Keep most diverse solutions
        objs = Archive.objs;
        Dis = pdist2(objs, objs);
        Dis(logical(eye(length(Dis)))) = inf;
        while length(Archive) > maxArch
            [~, worst] = max(min(Dis, [], 2));
            Archive(worst) = [];
            Dis(worst, :) = [];
            Dis(:, worst) = [];
        end
    end
end
