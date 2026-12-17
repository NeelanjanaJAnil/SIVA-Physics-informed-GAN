function dataRaw = acquireData(config)
    % acquireData - Reads serial data from Arduino UNO via serialport
    
    disp(['[ACQUISITION] Connecting to Arduino on ', config.daq.port, '...']);
    try
        s = serialport(config.daq.port, config.daq.baudRate);
        configureTerminator(s, "CR/LF");
        flush(s);
        disp('[ACQUISITION] Connected. Starting acquisition...');
    catch e
        error('[ACQUISITION] Failed to connect to Arduino. Check COM port. Error: %s', e.message);
    end
    
    N = config.daq.duration * config.daq.fs;
    t = zeros(N, 1);
    f = zeros(N, 1);
    a = zeros(N, 1);
    
    tic;
    idx = 1;
    while toc < config.daq.duration && idx <= N
        str = readline(s);
        vals = sscanf(str, '%f,%f,%f');
        if length(vals) == 3
            t(idx) = vals(1);
            f(idx) = vals(2);
            a(idx) = vals(3);
            idx = idx + 1;
        end
    end
    
    dataRaw.t = t(1:idx-1);
    dataRaw.force = f(1:idx-1);
    dataRaw.acceleration = a(1:idx-1);
    dataRaw.fs = config.daq.fs;
    
    clear s;
    disp('[ACQUISITION] Acquisition complete.');
    
    % Save raw data
    if ~exist(config.paths.dataRaw, 'dir')
        mkdir(config.paths.dataRaw);
    end
    filename = fullfile(config.paths.dataRaw, ['experiment_', datestr(now, 'yyyymmdd_HHMMSS'), '.mat']);
    save(filename, 'dataRaw');
    disp(['[ACQUISITION] Raw data saved to ', filename]);
end
