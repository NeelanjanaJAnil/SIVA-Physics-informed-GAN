function data = acquireFreeFallSerial(comPort, dropMassGrams, dropHeightCm)
    % acquireFreeFallSerial - Captures and logs Arduino MPU-6050 serial data
    % for the cantilever beam freefall drop test.
    %
    % Usage:
    %   data = acquireFreeFallSerial('COM3', 50, 5);
    %   (Connects to COM3, logs 50g mass drop from 5cm, saves to CSV)
    
    if nargin < 1 || isempty(comPort)
        comPort = 'COM3'; % Default Arduino port
    end
    if nargin < 2 || isempty(dropMassGrams)
        dropMassGrams = 50; % Default: 50g
    end
    if nargin < 3 || isempty(dropHeightCm)
        dropHeightCm = 5.0; % Default: 5 cm
    end
    
    baudRate = 115200;
    fs = 100; % Expected 100 Hz
    recordDuration = 6.0; % Record 6 seconds total
    
    outputCsvName = sprintf('freefall_drop_%dg_%dcm.csv', round(dropMassGrams), round(dropHeightCm));
    
    fprintf('=======================================================\n');
    fprintf('  SIVA FREEFALL DROP TEST SERIAL ACQUISITION          \n');
    fprintf('  Target Port: %s | Baud: %d                     \n', comPort, baudRate);
    fprintf('  Drop Mass:   %g g | Drop Height: %g cm          \n', dropMassGrams, dropHeightCm);
    fprintf('  Theoretical Impact Velocity: v = %.3f m/s            \n', sqrt(2 * 9.80665 * (dropHeightCm/100)));
    fprintf('  Output File: %s                                     \n', outputCsvName);
    fprintf('=======================================================\n\n');
    
    disp('[ACQUISITION] Connecting to Arduino...');
    try
        s = serialport(comPort, baudRate);
        configureTerminator(s, "LF");
        flush(s);
        disp('[ACQUISITION] Serial connection established.');
    catch ME
        warning('[ACQUISITION] Could not open %s. (%s)', comPort, ME.message);
        disp('[ACQUISITION] Please check that the Arduino is plugged in and the COM port is correct.');
        data = [];
        return;
    end
    
    % Flush startup text headers until CSV header appears
    disp('[ACQUISITION] Synchronizing data stream...');
    syncStart = tic;
    while toc(syncStart) < 4.0
        if s.NumBytesAvailable > 0
            lineStr = readline(s);
            if contains(lineStr, 'time_seconds')
                break;
            end
        end
    end
    
    disp('-------------------------------------------------------');
    disp('  READY FOR DROP! Position mass 5 cm above beam tip.  ');
    disp('  RELEASE THE MASS NOW! Capturing acceleration...     ');
    disp('-------------------------------------------------------');
    
    % Prepare live plot figure
    hFig = figure('Name', sprintf('SIVA Live Drop Capture: %dg at %dcm', round(dropMassGrams), round(dropHeightCm)), ...
                  'Color', 'w', 'Position', [100, 100, 800, 450]);
    hAx = axes('Parent', hFig);
    grid(hAx, 'on'); box(hAx, 'on'); hold(hAx, 'on');
    hLine = plot(hAx, 0, 0, 'Color', [0.05, 0.35, 0.75], 'LineWidth', 1.3);
    xlabel(hAx, 'Time (seconds)', 'FontSize', 11, 'FontWeight', 'bold');
    ylabel(hAx, 'Acceleration (m/s^2)', 'FontSize', 11, 'FontWeight', 'bold');
    title(hAx, sprintf('Live Freefall Impact & Decay | Drop Mass: %dg, Height: %dcm', round(dropMassGrams), round(dropHeightCm)), ...
          'FontSize', 12, 'FontWeight', 'bold');
    
    t_buf = zeros(fs * recordDuration, 1);
    a_buf = zeros(fs * recordDuration, 1);
    sampleCount = 0;
    
    captureStart = tic;
    lastPlotUpdate = tic;
    
    while toc(captureStart) < recordDuration && ishandle(hFig)
        if s.NumBytesAvailable > 0
            lineStr = readline(s);
            vals = sscanf(lineStr, '%f,%f,%f,%f');
            if length(vals) >= 4
                sampleCount = sampleCount + 1;
                t_buf(sampleCount) = vals(1);
                a_buf(sampleCount) = vals(4);
            elseif length(vals) == 2
                sampleCount = sampleCount + 1;
                t_buf(sampleCount) = vals(1);
                a_buf(sampleCount) = vals(2);
            end
            
            % Update live plot at 20 Hz
            if toc(lastPlotUpdate) > 0.05 && sampleCount > 5
                set(hLine, 'XData', t_buf(1:sampleCount) - t_buf(1), 'YData', a_buf(1:sampleCount));
                xlim(hAx, [0, max(1, t_buf(sampleCount) - t_buf(1))]);
                drawnow limitrate;
                lastPlotUpdate = tic;
            end
        end
    end
    
    % Close serial port safely
    clear s;
    disp('[ACQUISITION] Serial session closed.');
    
    t_data = t_buf(1:sampleCount);
    a_data = a_buf(1:sampleCount);
    
    if isempty(t_data)
        error('[ACQUISITION] No data samples received. Verify Arduino sketch and baud rate.');
    end
    
    % Normalize timestamps to start at t = 0
    t_data = t_data - t_data(1);
    
    % Package structure
    data.time = t_data;
    data.acceleration = a_data;
    data.dropMassGrams = dropMassGrams;
    data.dropHeightCm = dropHeightCm;
    data.impactVelocity = sqrt(2 * 9.80665 * (dropHeightCm / 100));
    data.sampleCount = sampleCount;
    
    % Write clean CSV file matching SIVA pipeline format
    fid = fopen(outputCsvName, 'w');
    fprintf(fid, 'time_seconds,force_raw,force_fresh,acceleration_mps2\n');
    for i = 1:sampleCount
        fprintf(fid, '%.6f,0,0,%.6f\n', t_data(i), a_data(i));
    end
    fclose(fid);
    
    fprintf('\n[SUCCESS] Saved %d data points to %s\n', sampleCount, outputCsvName);
    fprintf('  Peak Impact Acceleration: %.2f m/s^2 (%.2f g)\n', max(abs(a_data)), max(abs(a_data))/9.80665);
    fprintf('  Ready for analysis in run_freefall_drop_study.m!\n\n');
end
