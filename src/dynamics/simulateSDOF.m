function a_sim = simulateSDOF(m, c, k, f, t)
    % simulateSDOF - Simulates expected acceleration response of SDOF system
    % Uses a custom RK4 integrator to avoid Control System Toolbox (lsim) errors
    
    N = length(t);
    a_sim = zeros(N, 1);
    
    % Force f to be a column vector
    f = f(:);
    
    % State variables: x(1) = displacement, x(2) = velocity
    x = [0; 0];
    
    % State space matrices
    A = [0 1; -k/m -c/m];
    B = [0; 1/m];
    C = [-k/m -c/m];
    D = 1/m;
    
    for i = 1:N-1
        dt = t(i+1) - t(i);
        if dt <= 0
            dt = 1e-4; % Prevent error from duplicate timestamps
        end
        
        % Sub-stepping: guarantees numerical stability regardless of input or stiffness
        nSub = max(1, ceil(dt / 0.001));
        dt_sub = dt / nSub;
        
        for s = 1:nSub
            k1 = A * x + B * f(i);
            k2 = A * (x + k1*dt_sub/2) + B * f(i);
            k3 = A * (x + k2*dt_sub/2) + B * f(i);
            k4 = A * (x + k3*dt_sub) + B * f(i);
            
            x = x + (dt_sub/6) * (k1 + 2*k2 + 2*k3 + k4);
        end
        
        % Current acceleration
        a_sim(i) = C * x + D * f(i);
    end
    
    % Last point calculation
    a_sim(N) = C * x + D * f(N);
end
