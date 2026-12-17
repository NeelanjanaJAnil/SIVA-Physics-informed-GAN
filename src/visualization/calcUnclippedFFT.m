function [fn_est, f_axis, avg_spec, inliers, fn_candidates] = calcUnclippedFFT(a, t, fs)
    % calcUnclippedFFT - Extracts natural frequency from unclipped free decay
    % Automatically screens out impact shock, sensor saturation, and
    % anomalous double-strikes or clamp hits via inlier filtering.
    
    a_det = a(:) - mean(a);
    t = t(:);
    
    % Find major impact peaks (threshold > 15 m/s^2, refractory >= 0.6 s)
    peaks = [];
    for i = 2:length(a_det)-1
        if abs(a_det(i)) > 15 && abs(a_det(i)) >= abs(a_det(i-1)) && abs(a_det(i)) >= abs(a_det(i+1))
            if isempty(peaks) || (t(i) - peaks(end) > 0.6)
                peaks(end+1) = t(i);
            end
        end
    end
    
    n_fft = 4096; % High-resolution FFT grid (df = fs / 4096 ~ 0.024 Hz)
    f_axis = (0:n_fft/2)' * (fs / n_fft);
    specs = [];
    fn_candidates = [];
    
    if isempty(peaks)
        % Fallback if no peaks over 15 m/s^2: global unwindowed FFT
        Y = fft(a_det, n_fft);
        mag = abs(Y(1:n_fft/2 + 1));
        mag(1) = 0;
        taper = 1 - exp(-(f_axis / 3.8).^2);
        mag = mag .* taper;
        band = f_axis >= 5.0 & f_axis <= 35.0;
        f_sub = f_axis(band);
        [~, m_idx] = max(mag(band));
        fn_est = f_sub(m_idx);
        avg_spec = mag / max(mag);
        inliers = fn_est;
        return;
    end
    
    for p_i = 1:length(peaks)
        p_t = peaks(p_i);
        t_start = p_t + 0.05; % 50 ms post-impact (bypasses impact shock & clipping)
        t_end = p_t + 0.85;   % 800 ms linear decay window
        if p_i < length(peaks)
            t_end = min(t_end, peaks(p_i+1) - 0.05);
        end
        
        mask = t >= t_start & t <= t_end;
        a_win = a_det(mask);
        
        if length(a_win) > 20
            % Subtract local window mean to eliminate DC bias
            a_win_det = a_win - mean(a_win);
            
            % Zero-padding to n_fft
            Y = fft(a_win_det, n_fft);
            mag = abs(Y(1:n_fft/2 + 1));
            
            % Enforce physical zero at f = 0 (no DC acceleration on elastic structure)
            mag(1) = 0;
            taper = 1 - exp(-(f_axis / 3.8).^2);
            mag = mag .* taper;
            
            specs(:, end+1) = mag;
            
            % Identify candidate peak in 5.0 - 30.0 Hz band
            band = f_axis >= 5.0 & f_axis <= 30.0;
            f_b = f_axis(band);
            [~, top_idx] = max(mag(band));
            cand_f = f_b(top_idx);
            fn_candidates(end+1) = cand_f;
        end
    end
    
    if ~isempty(fn_candidates)
        % Statistical inlier rejection for double-strikes or clamp hits:
        % Any candidate deviating by > 2.5 Hz from the initial median is pruned.
        med_raw = median(fn_candidates);
        inlier_idx = find(abs(fn_candidates - med_raw) <= 2.5);
        
        if ~isempty(inlier_idx)
            inliers = fn_candidates(inlier_idx);
            fn_est = median(inliers);
            avg_spec = mean(specs(:, inlier_idx), 2);
        else
            inliers = fn_candidates;
            fn_est = med_raw;
            avg_spec = mean(specs, 2);
        end
    else
        fn_est = 15.0;
        inliers = [];
        avg_spec = zeros(size(f_axis));
    end
    
    if max(avg_spec) > 0
        avg_spec = avg_spec / max(avg_spec);
    end
end
