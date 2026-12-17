function s = connectArduino(config)
    % connectArduino - Connects to the Arduino via serialport
    disp(['Connecting to Arduino on ', config.daq.port, '...']);
    try
        s = serialport(config.daq.port, config.daq.baudRate);
        configureTerminator(s, "CR/LF");
        flush(s);
        disp('Connected.');
    catch e
        error('Failed to connect to Arduino. Error: %s', e.message);
    end
end
