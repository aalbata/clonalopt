function [x, fval] = fminbnd(fun, a, b, varargin)
%FMINBND Smallest value of a function between a and b, for GNU Octave.
%   The official code of RC24 calls fminbnd for a gripping force that is
%   complex for some designs. MATLAB compares complex numbers by their real
%   parts, GNU Octave by their absolute values, and the two programs then
%   find different values. evaluate_points uses this function in place of
%   the one of GNU Octave. It is the method of Forsythe, Malcolm and Moler
%   (Computer Methods for Mathematical Computations, 1977): golden section
%   steps and parabolic interpolation. It compares real parts and uses the
%   default options of MATLAB, a tolerance of 1e-4 and 500 evaluations.

golden_ratio = 0.5 * (3 - sqrt(5));
x = a + golden_ratio * (b - a);
fval = fun(x);
second = x;
f_second = fval;
third = x;
f_third = fval;
step = 0;
older_step = 0;
evaluations = 1;
middle = 0.5 * (a + b);
tol = sqrt(eps) * abs(x) + 1e-4 / 3;
while abs(x - middle) > real(2 * tol - 0.5 * (b - a)) && evaluations < 500
    use_golden = true;
    if abs(older_step) > tol
        r = (x - second) * (fval - f_third);
        q = (x - third) * (fval - f_second);
        p = (x - third) * q - (x - second) * r;
        q = 2 * (q - r);
        if real(q) > 0
            p = -p;
        end
        q = abs(q);
        r = older_step;
        older_step = step;
        if abs(p) < abs(0.5 * q * r) && real(p) > real(q * (a - x)) && real(p) < real(q * (b - x))
            use_golden = false;
            step = p / q;
            trial = x + step;
            if real(trial - a) < 2 * tol || real(b - trial) < 2 * tol
                step = tol * direction(middle - x);
            end
        end
    end
    if use_golden
        if real(x) >= real(middle)
            older_step = a - x;
        else
            older_step = b - x;
        end
        step = golden_ratio * older_step;
    end
    trial = x + direction(step) * max(abs(step), tol);
    f_trial = fun(trial);
    evaluations = evaluations + 1;
    if real(f_trial) <= real(fval)
        if real(trial) >= real(x)
            a = x;
        else
            b = x;
        end
        third = second;
        f_third = f_second;
        second = x;
        f_second = fval;
        x = trial;
        fval = f_trial;
    else
        if real(trial) < real(x)
            a = trial;
        else
            b = trial;
        end
        if real(f_trial) <= real(f_second) || second == x
            third = second;
            f_third = f_second;
            second = trial;
            f_second = f_trial;
        elseif real(f_trial) <= real(f_third) || third == x || third == second
            third = trial;
            f_third = f_trial;
        end
    end
    middle = 0.5 * (a + b);
    tol = sqrt(eps) * abs(x) + 1e-4 / 3;
end
end

function s = direction(step)
% Sign of the step, 1 for a step of zero.
s = sign(step) + (step == 0);
end

% SPDX-License-Identifier: MIT
% Copyright (c) 2026 Ali Al Bataineh
