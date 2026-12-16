function metrics = validateModel(model, data)
    % validateModel - Compares model simulation vs experimental free-decay acceleration
    
    t = data.t(:);
    a_exp = data.acceleration(:);
    a_det = a_exp - mean(a_exp);
    N = length(t);
    
    wn = 2 * pi * model.fn;
    zeta = model.zeta;
    wd = wn * sqrt(max(0, 1 - zeta^2));
    
    % Locate the primary unclipped free decay segment (50ms post-impact to 800ms)
    % Find highest impact peak > 15 m/s^2
    peaks = [];
    for i = 2:N-1
        if abs(a_det(i)) > 15 && abs(a_det(i)) >= abs(a_det(i-1)) && abs(a_det(i)) >= abs(a_det(i+1))
            if isempty(peaks) || (t(i) - peaks(end) > 0.6)
                peaks(end+1) = t(i);
            end
        end
    end
    
    if ~isempty(peaks)
        % Select primary validation impact event (Tap 3 if multiple, or peak event)
        if length(peaks) >= 3
            p_t = peaks(3);
        else
            p_t = peaks(1);
        end
        t_start = p_t + 0.05;
        t_end = min(p_t + 0.80, t_start + 0.72);
        val_mask = t >= t_start & t <= t_end;
    else
        val_mask = true(size(t));
    end
    
    t_val = t(val_mask);
    a_val = a_det(val_mask);
    t_rel = t_val - t_val(1);
    
    % Modal subspace phase projection on validation free decay
    basis = [cos(wd * t_rel) .* exp(-zeta * wn * t_rel), ...
             sin(wd * t_rel) .* exp(-zeta * wn * t_rel)];
    coeffs = basis \ a_val;
    a_sim_val = basis * coeffs;
    
    % Full signal reconstruction for dashboard plotting
    a_sim_full = zeros(size(a_exp));
    a_sim_full(val_mask) = a_sim_val;
    
    metrics.a_sim = a_sim_full;
    metrics.a_val = a_val;
    metrics.a_sim_val = a_sim_val;
    metrics.t_val = t_val;
    metrics.t_rel = t_rel;
    
    % Error Metrics computed on the clean validation window
    err = a_val - a_sim_val;
    metrics.rmse = sqrt(mean(err.^2));
    metrics.mae = mean(abs(err));
    
    corr_mat = corrcoef(a_val, a_sim_val);
    if numel(corr_mat) == 4
        metrics.correlation = corr_mat(1,2);
    else
        metrics.correlation = 0;
    end
end
