function evaluate_points(official_dir, points_dir, out_dir, problems)
%EVALUATE_POINTS Evaluate the official CEC 2020 real-world constrained
%functions at given designs, one design per call.
%   Reads the designs of problem k from RCkk.csv in points_dir (one design
%   per row, no header) and writes the objective, the inequality values and
%   the equality values to RCkk.csv in out_dir, one row per design, with 17
%   significant digits. The problem data that the official code keeps
%   between calls are reset before each problem. program.txt records the
%   program and its version, and summary.csv the number of values, the
%   largest imaginary part and the time of each problem. The optional list
%   problems (default 1:57) allows several instances of the program to
%   share the work and the folder. Runs in MATLAB and in GNU Octave, where
%   the folder octave provides the function fminbnd that RC24 needs.

if nargin < 4
    problems = 1:57;
end
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
start_dir = pwd;
restore = onCleanup(@() cd(start_dir));
cd(points_dir);
points_dir = pwd;
cd(start_dir);
cd(out_dir);
out_dir = pwd;
cd(start_dir);
cd(official_dir);
global initial_flag

if exist('OCTAVE_VERSION', 'builtin')
    program = ['GNU Octave ' version];
    warning('off', 'Octave:shadowed-function');
    addpath(fullfile(fileparts(mfilename('fullpath')), 'octave'));
else
    program = ['MATLAB ' version];
end
fid = fopen(fullfile(out_dir, 'program.txt'), 'w');
fprintf(fid, '%s\n', program);
fclose(fid);

summary = fullfile(out_dir, 'summary.csv');
if ~exist(summary, 'file')
    fid = fopen(summary, 'w');
    fprintf(fid, 'problem,designs,inequality_values,equality_values,largest_imaginary_part,seconds\n');
    fclose(fid);
end
for k = problems
    file = fullfile(points_dir, sprintf('RC%02d.csv', k));
    if ~exist(file, 'file')
        error('there is no file %s', file);
    end
    X = dlmread(file, ',');
    n = size(X, 1);
    clear cec20_func
    initial_flag = 0;
    t0 = tic;
    for i = 1:n
        % The official function returns g and h through a conjugate
        % transpose; only their real parts are used.
        [f, g, h] = cec20_func(X(i, :), k);
        row = [f(1), reshape(g, 1, []), reshape(h, 1, [])];
        if i == 1
            Y = complex(zeros(n, numel(row)));
            counts = [numel(g), numel(h)];
        end
        Y(i, :) = row;
    end
    seconds = toc(t0);
    fid = fopen(fullfile(out_dir, sprintf('RC%02d.csv', k)), 'w');
    format_row = [repmat('%.17g,', 1, size(Y, 2) - 1), '%.17g\n'];
    fprintf(fid, format_row, real(Y).');
    fclose(fid);
    fid = fopen(summary, 'a');
    fprintf(fid, 'RC%02d,%d,%d,%d,%.6g,%.2f\n', k, n, counts(1), counts(2), max(abs(imag(Y(:)))), seconds);
    fclose(fid);
    fprintf('RC%02d %8.2f s\n', k, seconds);
end
end

% SPDX-License-Identifier: MIT
% Copyright (c) 2026 Ali Al Bataineh
