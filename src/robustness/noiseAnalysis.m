function robResults = noiseAnalysis(data, baseModel, config)
    % noiseAnalysis - Tests parameter stability under noise
    disp('[ROBUSTNESS] Running noise robustness analysis...');
    
    levels = config.robustness.noiseLevels;
    robResults.noiseLevels = levels;
    robResults.fn = zeros(size(levels));
    robResults.k = zeros(size(levels));
    
    for i = 1:length(levels)
        % Inject artificial noise into experimental acceleration
        noise_variance = var(data.acceleration) * levels(i);
        noise = sqrt(noise_variance) * randn(size(data.acceleration));
        
        noisyData = data;
        noisyData.acceleration = data.acceleration + noise;
        
        % Re-identify
        idMod = frequencyDomainIdentification(noisyData, baseModel);
        robResults.fn(i) = idMod.fn;
        robResults.k(i) = idMod.k;
    end
    disp('[ROBUSTNESS] Analysis complete.');
end
