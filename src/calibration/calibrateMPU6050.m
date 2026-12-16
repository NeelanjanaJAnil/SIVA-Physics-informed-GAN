function offsets = calibrateMPU6050(config)
    % calibrateMPU6050 - Estimates stationary offset for MPU6050
    disp('========================================');
    disp('        MPU6050 CALIBRATION             ');
    disp('========================================');
    disp('Keep the accelerometer perfectly stationary.');
    
    % Acquire a short sample of data
    disp('Acquiring 5 seconds of stationary data...');
    config.daq.duration = 5;
    data = acquireData(config);
    
    % Calculate offsets
    offsets.accel_mean = mean(data.acceleration);
    offsets.accel_std = std(data.acceleration);
    
    fprintf('Stationary Acceleration Offset: %.4f m/s^2\n', offsets.accel_mean);
    fprintf('Noise Std Dev: %.4f m/s^2\n', offsets.accel_std);
    
    disp('You can subtract this offset in preprocessData.m if necessary.');
end
