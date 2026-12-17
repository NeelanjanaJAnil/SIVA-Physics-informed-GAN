function robResults = samplingAnalysis(data, baseModel, config)
    % samplingAnalysis - Analyzes effect of different downsampling rates
    disp('[ROBUSTNESS] Running sampling rate robustness analysis...');
    rates = config.robustness.samplingRates;
    
    for i = 1:length(rates)
        target_fs = rates(i);
        if target_fs < data.fs
            downsample_factor = floor(data.fs / target_fs);
            dsData.t = downsample(data.t, downsample_factor);
            dsData.force = downsample(data.force, downsample_factor);
            dsData.acceleration = downsample(data.acceleration, downsample_factor);
            dsData.fs = data.fs / downsample_factor;
            
            idMod = frequencyDomainIdentification(dsData, baseModel);
            robResults.fn(i) = idMod.fn;
            robResults.k(i) = idMod.k;
        else
            robResults.fn(i) = NaN;
            robResults.k(i) = NaN;
        end
    end
end
