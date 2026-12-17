function k = theoreticalStiffness(E, I, L)
    % theoreticalStiffness - Calculates theoretical cantilever stiffness
    k = (3 * E * I) / (L^3);
end
