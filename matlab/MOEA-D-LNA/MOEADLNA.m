classdef MOEADLNA < ALGORITHM
% <2021> <multi/many> <real/integer/label/binary/permutation>
% MOEA/D with Local Neighborhood Adaptation of weight vectors
% t_on  ---  50 --- Generation to start weight adaptation
% t_off --- 200 --- Generation to stop weight adaptation
% delta --- 0.9 --- Probability of selecting parents from neighborhood
% nr    ---   2 --- Maximum number of solutions replaced by each offspring

%------------------------------- Reference --------------------------------
% L. Junqueira, I. Meneghini, and F. G. Guimaraes. Local Neighborhood-Based
% Adaptation of Weights in Multi-Objective Evolutionary Algorithms Based on
% Decomposition. IEEE CEC, 2021, pp. 1454-1461.
%------------------------------- Copyright --------------------------------
% Copyright (c) 2026 BIMK Group. You are free to use the PlatEMO for
% research purposes. All publications which use this platform or any code
% in the platform should acknowledge the use of "PlatEMO" and reference "Ye
% Tian, Ran Cheng, Xingyi Zhang, and Yaochu Jin, PlatEMO: A MATLAB platform
% for evolutionary multi-objective optimization [educational forum], IEEE
% Computational Intelligence Magazine, 2017, 12(4): 73-87".
%--------------------------------------------------------------------------

    methods
        function main(Algorithm,Problem)
            %% Parameter setting
            [t_on, t_off, delta, nr] = Algorithm.ParameterSet(50, 200, 0.9, 2);

            %% Generate the weight vectors (Riesz s-Energy)
            [W, Problem.N] = UniformPoint(Problem.N, Problem.M, 'MUD');
            T = max(2, ceil(Problem.N / 10));

            %% Detect the neighbours of each solution
            B = pdist2(W, W);
            [~, B] = sort(B, 2);
            B = B(:, 1:T);

            %% Generate random population
            Population = Problem.Initialization();
            Z = min(Population.objs, [], 1);
            Znad = max(Population.objs, [], 1);

            %% Initialize external archive
            Archive = Population.best();

            %% Optimization
            gen = 0;
            while Algorithm.NotTerminated(Population)
                gen = gen + 1;

                % Dynamic normalization
                Z = min(Z, min(Population.objs, [], 1));
                Znad = max(Znad, max(Population.objs, [], 1));

                % For each solution
                for i = 1 : Problem.N
                    % Choose mating pool
                    if rand < delta
                        P = B(i, randperm(size(B, 2)));
                    else
                        P = randperm(Problem.N);
                    end

                    % Generate an offspring
                    Offspring = OperatorGAhalf(Problem, Population(P(1:2)));

                    % Update ideal and nadir points
                    Z = min(Z, Offspring.obj);
                    Znad = max(Znad, Offspring.obj);

                    % Update subproblem i and neighbors by Tchebycheff with normalization
                    normRange = max(Znad - Z, 1e-10);
                    normPop = (Population.objs - Z) ./ normRange;
                    normOff = (Offspring.obj - Z) ./ normRange;

                    g_curr = max(abs(normPop(i, :)) .* W(i, :), [], 2);
                    g_off  = max(abs(normOff) .* W(i, :), [], 2);

                    if g_off < g_curr
                        Population(i) = Offspring;
                    end

                    % Update neighbors (max nr replacements)
                    replacements = 0;
                    for j = 1 : length(P)
                        if replacements >= nr
                            break;
                        end
                        g_j = max(abs(normPop(P(j), :)) .* W(P(j), :), [], 2);
                        g_off_j = max(abs(normOff) .* W(P(j), :), [], 2);
                        if g_off_j < g_j
                            Population(P(j)) = Offspring;
                            replacements = replacements + 1;
                        end
                    end
                end

                % Update external archive
                Archive = UpdateArchive(Archive, Population);

                % Weight adaptation phase
                if gen >= t_on && gen <= t_off
                    mdpVal = MDP(Population, W);
                    if mdpVal <= 0.01
                        [Population, W] = AdaptWeights(Population, W, Z, Znad, Archive, Problem);
                        % Recompute neighborhoods
                        B = pdist2(W, W);
                        [~, B] = sort(B, 2);
                        B = B(:, 1:T);
                    end
                end
            end
        end
    end
end
