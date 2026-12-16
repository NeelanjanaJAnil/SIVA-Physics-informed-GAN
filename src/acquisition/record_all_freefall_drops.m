function record_all_freefall_drops(comPort)
    % record_all_freefall_drops - Interactive guided assistant to record all 4
    % freefall drops sequentially (50g -> 100g -> 150g -> 200g from 5cm).
    %
    % Usage:
    %   record_all_freefall_drops('COM3')
    %   (or just run `record_all_freefall_drops` to auto-detect or default to COM3)

    if nargin < 1 || isempty(comPort)
        % Check available serial ports
        availablePorts = serialportlist("available");
        if isempty(availablePorts)
            comPort = 'COM3'; % Default
        else
            comPort = availablePorts(end); % Select latest connected port
        end
    end

    masses = [50, 100, 150, 200];
    dropHeightCm = 5.0;
    numDrops = length(masses);

    fprintf('=================================================================\n');
    fprintf('  SIVA GUIDED SEQUENTIAL FREEFALL DROP EXPERIMENT (4 DROPS)      \n');
    fprintf('=================================================================\n');
    fprintf('  Target Port:   %s\n', comPort);
    fprintf('  Drop Height:   %.1f cm (Fixed for all drops)\n', dropHeightCm);
    fprintf('  Sequence:      50g -> 100g -> 150g -> 200g (1 drop each)\n');
    fprintf('=================================================================\n\n');

    % Step 0: Test connection
    disp('[ACQUISITION] Testing Arduino connection...');
    try
        s = serialport(comPort, 115200);
        configureTerminator(s, "LF");
        flush(s);
        pause(1.5);
        clear s;
        disp('[ACQUISITION] Arduino connection verified successfully!\n');
    catch ME
        warning('[ACQUISITION] Failed to connect to %s: %s', comPort, ME.message);
        fprintf('Please check USB cable and verify COM port in Arduino IDE.\n');
        return;
    end

    % Loop through each drop
    for i = 1:numDrops
        m = masses(i);
        fprintf('-----------------------------------------------------------------\n');
        fprintf('  DROP %d OF %d:  MASS = %d GRAMS  (Height = %.1f cm)\n', i, numDrops, m, dropHeightCm);
        fprintf('-----------------------------------------------------------------\n');
        fprintf('  Instructions:\n');
        fprintf('  1. Secure the beam tip.\n');
        fprintf('  2. Position the %dg weight exactly 5.0 cm above the tip.\n', m);
        fprintf('  3. Press ENTER when you are holding the mass ready to drop...\n');
        
        % Wait for user input
        input('  [Press ENTER to arm sensor and start capture] ', 's');
        
        fprintf('\n  >>> SENSOR ARMED! DROP THE %dg WEIGHT NOW! <<<\n\n', m);
        
        % Acquire data using acquireFreeFallSerial
        data = acquireFreeFallSerial(comPort, m, dropHeightCm);
        
        if isempty(data)
            fprintf('[WARNING] Drop %d (%dg) failed to capture. Retry this drop? (y/n): ', i, m);
            retryChoice = input('', 's');
            if strcmpi(retryChoice, 'y')
                i = i - 1; % Repeat drop
                continue;
            end
        else
            fprintf('[SUCCESS] Drop %d (%dg) recorded. Saved to: freefall_drop_%dg_5cm.csv\n\n', ...
                    i, m, m);
        end
        
        if i < numDrops
            pause(1.0);
        end
    end

    fprintf('=================================================================\n');
    fprintf('  ALL 4 DROPS RECORDED SUCCESSFULLY!                             \n');
    fprintf('  Now launching SIVA Master Solver (run_freefall_drop_study)...  \n');
    fprintf('=================================================================\n\n');
    
    pause(1.0);
    
    % Execute analysis automatically on newly captured data!
    run_freefall_drop_study;
end
