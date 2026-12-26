function make_random_check(official_dir, out_dir, n_points)
%MAKE_RANDOM_CHECK Evaluate the official CEC 2020 real-world constrained
%functions one candidate per call at n_points uniform random points per
%problem (rng(7000 + k, 'twister')) and save X, F, G, H (real parts) and the
%largest imaginary parts to RCxx.mat. The constraint outputs of the official
%function are transposed back without conjugation.

if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
start_dir = pwd;
restore = onCleanup(@() cd(start_dir));
cd(out_dir);
out_dir = pwd;
cd(start_dir);
cd(official_dir);
global initial_flag
for k = 1:57
    clear cec20_func
    initial_flag = 0;
    par = Cal_par(k);
    D = par.n;
    xl = reshape(par.xmin, 1, []);
    xu = reshape(par.xmax, 1, []);
    rng(7000 + k, 'twister');
    X = xl + (xu - xl) .* rand(n_points, D);
    [f1, g1, h1] = cec20_func(X(1, :), k);
    F = complex(zeros(n_points, 1));
    G = complex(zeros(n_points, numel(g1)));
    H = complex(zeros(n_points, numel(h1)));
    t0 = tic;
    for i = 1:n_points
        [fi, gi, hi] = cec20_func(X(i, :), k);
        F(i) = fi;
        G(i, :) = reshape(gi, 1, []);
        H(i, :) = reshape(hi, 1, []);
    end
    seconds = toc(t0);
    imag_max = [max(abs(imag(F(:)))), max(abs(imag([G(:); 0]))), max(abs(imag([H(:); 0])))];
    F = real(F); G = real(G); H = real(H);
    save(fullfile(out_dir, sprintf('RC%02d.mat', k)), 'X', 'F', 'G', 'H', 'imag_max', 'seconds', '-v7');
    fprintf('RC%02d %8.2f s\n', k, seconds);
end
end

% SPDX-License-Identifier: MIT
% Copyright (c) 2026 Ali Al Bataineh
