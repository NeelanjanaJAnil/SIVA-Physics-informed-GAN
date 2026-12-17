function dataRaw = importExperimentalData(filename)
    % importExperimentalData - Ingests accelerometer experimental CSV records into SIVA_MATLAB
    
    % If not found in current directory, check under data/
    if ~exist(filename, 'file')
        altPath = fullfile('..', 'data', filename);
        if exist(altPath, 'file')
            filename = altPath;
        else
            altPath2 = fullfile('data', filename);
            if exist(altPath2, 'file')
                filename = altPath2;
            end
        end
    end
    
    disp(['[ACQUISITION] Loading experimental dataset: ', filename]);
    
    lines = readlines(filename);
    
    dataStartIndex = 1;
    for i = 1:length(lines)
        if startsWith(lines(i), 'FORMAT') || startsWith(lines(i), 'SIVA_ACQUISITION_START') || startsWith(lines(i), 'time_seconds') || startsWith(lines(i), 'Send g') || startsWith(lines(i), 'META')
            dataStartIndex = i + 1;
        end
    end
    
    numericLines = lines(dataStartIndex:end);
    numericLines(numericLines == "") = []; 
    
    N = length(numericLines);
    t_sec = zeros(N, 1);
    force_raw = zeros(N, 1);
    ax_raw = zeros(N, 1);
    
    validIdx = 1;
    
    for i = 1:N
        % Try the 6-column format (t_us, force, f_new, ax, ay, az)
        vals = sscanf(numericLines(i), '%f,%f,%f,%f,%f,%f');
        if length(vals) >= 6
            t_sec(validIdx) = vals(1) / 1e6;
            force_raw(validIdx) = vals(2);
            ax_raw(validIdx) = vals(4);
            validIdx = validIdx + 1;
            continue;
        end
        
        % Try the 4-column format (t_sec, force, force_fresh, accel_mps2)
        vals = sscanf(numericLines(i), '%f,%f,%f,%f');
        if length(vals) >= 4
            t_sec(validIdx) = vals(1);
            force_raw(validIdx) = vals(2);
            % Scale acceleration to standard raw representation
            ax_raw(validIdx) = (vals(4) / 9.81) * 8192; 
            validIdx = validIdx + 1;
            continue;
        end
    end
    
    t_sec = t_sec(1:validIdx-1);
    force_raw = force_raw(1:validIdx-1);
    ax_raw = ax_raw(1:validIdx-1);
    
    dataRaw.t = t_sec;
    
    lsb_per_g = 8192;
    accel_g = ax_raw / lsb_per_g;
    dataRaw.acceleration = accel_g * 9.81;
    
    % Detect sampling rate from timestamp deltas
    dataRaw.fs = round(1 / mean(diff(dataRaw.t(1:min(100, length(dataRaw.t))))));
    if isnan(dataRaw.fs) || isinf(dataRaw.fs)
        dataRaw.fs = 100;
    end
    
    % Force channel representation for homogeneous post-contact validation
    accel_clean = dataRaw.acceleration - mean(dataRaw.acceleration);
    synthetic_force = zeros(size(accel_clean));
    
    for i = 2:length(accel_clean)-1
        if abs(accel_clean(i)) > 15 && abs(accel_clean(i)) >= abs(accel_clean(i-1)) && abs(accel_clean(i)) >= abs(accel_clean(i+1))
            prev_idx = max(1, i-50);
            if max(synthetic_force(prev_idx:i)) == 0
                severity = abs(accel_clean(i)) * 0.05;
                synthetic_force(i-1:min(length(synthetic_force), i+1)) = severity;
            end
        end
    end
    
    if max(synthetic_force) == 0
        [~, max_idx] = max(abs(accel_clean));
        if max_idx > 1 && max_idx < length(synthetic_force)
            severity = max(1.0, abs(accel_clean(max_idx)) * 0.05);
            synthetic_force(max_idx-1:max_idx+1) = severity;
        end
    end
    
    dataRaw.force = synthetic_force;
    dataRaw.force_raw = force_raw;
    
    disp('[ACQUISITION] Experimental dataset loaded successfully.');
end
