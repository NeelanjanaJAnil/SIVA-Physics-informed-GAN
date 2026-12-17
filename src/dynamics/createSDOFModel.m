function model = createSDOFModel(config)
    % createSDOFModel - Calculates theoretical SDOF properties of the beam
    disp('[THEORY] Building theoretical model...');
    
    L = config.beam.L;
    b = config.beam.b;
    h = config.beam.h;
    E = config.beam.E;
    rho = config.beam.rho;
    
    % Area moment of inertia
    I = (b * h^3) / 12;
    
    % Theoretical stiffness (Cantilever)
    model.k = (3 * E * I) / (L^3);
    
    % Total mass
    mass_total = rho * b * h * L;
    
    % Equivalent modal mass for 1st mode
    model.m = (33/140) * mass_total;
    
    % Natural frequency
    model.wn = sqrt(model.k / model.m);
    model.fn = model.wn / (2*pi);
    
    % Assumed damping ratio
    model.zeta = 0.02; 
    model.c = 2 * model.zeta * sqrt(model.k * model.m);
    
    fprintf('[THEORY] Theoretical fn: %.2f Hz, k: %.2f N/m, m: %.4f kg\n', model.fn, model.k, model.m);
end
