function config = projectConfig()
    % projectConfig - Contains all configuration parameters for the SIVA project
    
    % --- Beam Properties (Theoretical) ---
    config.beam.L = 0.302; % Length (m)
    config.beam.b = 0.028; % Width (m)
    config.beam.h = 0.004; % Thickness (m)
    config.beam.E = 69e9; % Young's modulus (Aluminum, Pa)
    config.beam.rho = 2700; % Density (kg/m^3)
    
    % --- Sensor Calibration ---
    % Put your calculated calibration factor here
    % (e.g. 179510.0 based on your 100g weight test)
    config.sensor.calibration_factor = 179510.0; 
    
    % --- Acquisition Settings ---
    config.daq.port = 'COM3'; % UPDATE THIS to your Arduino Port
    config.daq.baudRate = 115200;
    config.daq.fs = 100; % Sampling frequency (Hz)
    config.daq.duration = 10; % seconds
    
    % --- Signal Processing ---
    config.process.fc = 45; % Low pass filter cutoff (Hz) - preserved up to 45 Hz
    
    % --- SIVA Thresholds ---
    config.siva.freq_error_threshold = 5.0; % Max acceptable frequency error (%)
    config.siva.rmse_threshold = 0.5; % Max acceptable RMSE for acceleration
    
    % --- Robustness Analysis ---
    config.robustness.noiseLevels = [0, 0.05, 0.1, 0.2];
    config.robustness.samplingRates = [50, 100, 200];
    
    % --- Directories ---
    config.paths.dataRaw = 'data/raw/';
    config.paths.dataProcessed = 'data/processed/';
    config.paths.results = 'data/results/';
end
