function isMismatch = detectMismatch(theoryModel, idModel, metrics, config)
    % detectMismatch - Detects if model mismatch exceeds thresholds
    freq_error = abs(theoryModel.fn - idModel.fn) / theoryModel.fn * 100;
    if freq_error > config.siva.freq_error_threshold || metrics.rmse > config.siva.rmse_threshold
        isMismatch = true;
    else
        isMismatch = false;
    end
end
