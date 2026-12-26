function check_persistent_state(official_dir, out_file)
%CHECK_PERSISTENT_STATE Show that the official CEC 2020 code keeps problem data
%between calls of different problems.
%   Problem RC37 is evaluated at the midpoint of its bounds twice: once after
%   resetting the global initial_flag and clearing the function (the procedure
%   of the organizers' Test_file.m), and once directly after an evaluation of
%   problem RC34 without that reset. Both results are written to out_file
%   (CSV, 17 significant digits): the objective and the largest absolute
%   difference in the equality constraints between the two calls.

start_dir = pwd;
restore = onCleanup(@() cd(start_dir));
[folder, name, extension] = fileparts(out_file);
if ~isempty(folder)
    cd(folder);
end
out_file = fullfile(pwd, [name extension]);
cd(start_dir);
cd(official_dir);
global initial_flag

par = Cal_par(37);
x = (reshape(par.xmin, 1, []) + reshape(par.xmax, 1, [])) / 2;

clear cec20_func
initial_flag = 0;
[f_clean, ~, h_clean] = cec20_func(x, 37);

clear cec20_func
initial_flag = 0;
par34 = Cal_par(34);
x34 = (reshape(par34.xmin, 1, []) + reshape(par34.xmax, 1, [])) / 2;
cec20_func(x34, 34);
[f_after, ~, h_after] = cec20_func(x, 37);

fid = fopen(out_file, 'w');
fprintf(fid, 'case,f,max_abs_h_difference\n');
fprintf(fid, 'RC37 with reset,%.17g,0\n', f_clean);
fprintf(fid, 'RC37 after RC34 without reset,%.17g,%.17g\n', f_after, max(abs(h_after(:) - h_clean(:))));
fclose(fid);
fprintf('%s\n', version);
end

% SPDX-License-Identifier: MIT
% Copyright (c) 2026 Ali Al Bataineh
