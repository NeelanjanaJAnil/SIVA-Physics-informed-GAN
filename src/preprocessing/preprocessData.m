function dataOut = preprocessData(dataIn, config)
    % preprocessData - Removes offset, scales to Newtons, detrends, and filters
    disp('[PREPROCESSING] Processing raw data...');
    
    dataOut.t = dataIn.t;
    dataOut.fs = dataIn.fs;
    
    % 1. Convert Raw Force to Newtons using the Calibration Factor (if in raw counts)
    calFactor = config.sensor.calibration_factor;
    if max(abs(dataIn.force)) > 1000
        force_newtons = dataIn.force / calFactor;
    else
        force_newtons = dataIn.force; % Already scaled in Newtons
    end
    
    % 2. Detrend (removes the zero-offset baseline automatically)
    f_detrend = detrend(force_newtons, 'constant');
    a_detrend = detrend(dataIn.acceleration, 'constant');
    
    % 3. Low-pass Filter
    if isfield(config.process, 'fc') && config.process.fc > 0
        [b, a_filt] = butter(4, config.process.fc / (dataIn.fs/2), 'low');
        dataOut.force = filtfilt(b, a_filt, f_detrend);
        dataOut.acceleration = filtfilt(b, a_filt, a_detrend);
    else
        dataOut.force = f_detrend;
        dataOut.acceleration = a_detrend;
    end
end
