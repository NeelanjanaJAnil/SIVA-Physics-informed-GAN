function idMod = estimateParameters(fn_exp, mass_assumed, zeta_assumed)
    % estimateParameters - Estimates k and c given fn and m
    wn = fn_exp * 2 * pi;
    idMod.m = mass_assumed;
    idMod.k = mass_assumed * (wn^2);
    idMod.c = 2 * zeta_assumed * sqrt(idMod.k * idMod.m);
    idMod.fn = fn_exp;
    idMod.zeta = zeta_assumed;
end
