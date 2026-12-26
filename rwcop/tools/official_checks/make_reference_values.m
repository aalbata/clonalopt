function make_reference_values(official_dir, out_dir)
%MAKE_REFERENCE_VALUES Evaluate the official CEC 2020 real-world constrained
%functions at fixed points and write the inputs and outputs to CSV files.
%   Points per problem: the lower bounds, the upper bounds, the midpoint, and
%   64 points drawn uniformly inside the bounds after rng(20261128 + k,
%   'twister'). Each problem is evaluated once as a batch and once row by
%   row. RCxx.csv holds the row-by-row (one candidate per call) results;
%   RCxx_batch.csv holds the batch results where they differ. Values are
%   written with 17 significant digits.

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
n_random = 64;

fid_v = fopen(fullfile(out_dir, 'matlab_version.txt'), 'w');
fprintf(fid_v, '%s\n', version);
fclose(fid_v);

fid_s = fopen(fullfile(out_dir, 'summary.csv'), 'w');
fprintf(fid_s, ['problem,D,gn,hn,g_cols,h_cols,n_points,max_imag_f,max_imag_g,max_imag_h,' ...
    'rowwise_exact,rowwise_max_abs_diff,rowwise_shape_ok,nonfinite_f,nonfinite_g,nonfinite_h,' ...
    'seconds_batch,status\n']);

for k = 1:57
    status = 'ok';
    D = NaN; gn = NaN; hn = NaN; gc = NaN; hc = NaN; n = NaN;
    im = [NaN NaN NaN]; exact = 0; dmax = NaN; shape_ok = 0; nf = [NaN NaN NaN]; t_batch = NaN;
    try
        clear cec20_func
        initial_flag = 0;
        par = Cal_par(k);
        D = par.n; gn = par.g; hn = par.h;
        xl = reshape(par.xmin, 1, []);
        xu = reshape(par.xmax, 1, []);
        rng(20261128 + k, 'twister');
        X = [xl; xu; (xl + xu) / 2; xl + (xu - xl) .* rand(n_random, D)];
        n = size(X, 1);

        t0 = tic;
        [f, g, h] = cec20_func(X, k);
        t_batch = toc(t0);
        % The official function returns g and h as (constraints x points)
        % through a conjugate transpose; transpose back without conjugation.
        g = g.'; h = h.';
        gc = size(g, 2); hc = size(h, 2);

        clear cec20_func
        initial_flag = 0;
        fr = zeros(size(f)); gr = zeros(size(g)); hr = zeros(size(h));
        shape_ok = 1;
        for i = 1:n
            [fi, gi, hi] = cec20_func(X(i, :), k);
            if numel(fi) == size(f, 2) && numel(gi) == gc && numel(hi) == hc
                fr(i, :) = fi(:).'; gr(i, :) = gi(:).'; hr(i, :) = hi(:).';
            else
                shape_ok = 0;
            end
        end
        exact = isequaln(fr, f) && isequaln(gr, g) && isequaln(hr, h);
        dall = abs([fr(:) - f(:); gr(:) - g(:); hr(:) - h(:)]);
        dall = dall(isfinite(dall));
        if isempty(dall), dmax = 0; else, dmax = max(dall); end

        im = [max(abs(imag(f(:)))), max(abs(imag([g(:); 0]))), max(abs(imag([h(:); 0])))];
        nf = [sum(~isfinite(f(:))), sum(~isfinite(g(:))), sum(~isfinite(h(:)))];

        hdr = [arrayfun(@(j) sprintf('x%d', j), 1:D, 'UniformOutput', false), {'f'}, ...
               arrayfun(@(j) sprintf('g%d', j), 1:gc, 'UniformOutput', false), ...
               arrayfun(@(j) sprintf('h%d', j), 1:hc, 'UniformOutput', false)];
        im = max(im, [max(abs(imag(fr(:)))), max(abs(imag([gr(:); 0]))), max(abs(imag([hr(:); 0])))]);
        write_matrix(fullfile(out_dir, sprintf('RC%02d.csv', k)), hdr, [X, real(fr), real(gr), real(hr)]);
        if ~exact
            write_matrix(fullfile(out_dir, sprintf('RC%02d_batch.csv', k)), hdr, [X, real(f), real(g), real(h)]);
        end
        if any(im > 0)
            write_matrix(fullfile(out_dir, sprintf('RC%02d_imag.csv', k)), hdr(D + 1:end), ...
                [imag(fr), imag(gr), imag(hr)]);
        end
    catch ME
        status = ['error: ' strrep(ME.message, ',', ';')];
    end
    fprintf(fid_s, '%d,%d,%d,%d,%d,%d,%d,%.6g,%.6g,%.6g,%d,%.6g,%d,%d,%d,%d,%.6f,%s\n', ...
        k, D, gn, hn, gc, hc, n, im(1), im(2), im(3), exact, dmax, shape_ok, nf(1), nf(2), nf(3), ...
        t_batch, status);
end
fclose(fid_s);
end

function write_matrix(path, header, M)
fid = fopen(path, 'w');
fprintf(fid, '%s\n', strjoin(header, ','));
fmt = [repmat('%.17g,', 1, size(M, 2) - 1), '%.17g\n'];
fprintf(fid, fmt, M.');
fclose(fid);
end

% SPDX-License-Identifier: MIT
% Copyright (c) 2026 Ali Al Bataineh
