function calibrateLoadCell()
    % calibrateLoadCell - Utility script to assist with HX711 load cell calibration
    disp('========================================');
    disp('        LOAD CELL CALIBRATION           ');
    disp('========================================');
    disp('1. Connect Arduino with HX711.');
    disp('2. Remove all weight from the load cell.');
    disp('3. Note the raw zero offset reading from Arduino Serial Monitor.');
    disp('4. Place a KNOWN reference weight on the load cell.');
    disp('5. Note the new raw reading.');
    disp(' ');
    
    knownWeight = input('Enter the known reference weight (in N or kg): ');
    rawZero = input('Enter the raw zero reading: ');
    rawLoaded = input('Enter the raw reading with reference weight: ');
    
    calibration_factor = (rawLoaded - rawZero) / knownWeight;
    
    fprintf('\n---> Calibration Factor: %.2f\n', calibration_factor);
    disp('Update the "calibration_factor" variable in SIVA_Acquisition.ino with this value.');
end
