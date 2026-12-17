function results = sivaWorkflow(theoryModel, idModel, data, initialMetrics, config)
    % sivaWorkflow - Executes SIVA (Validation and Adaptation)
    disp('================================================');
    disp('[SIVA] Executing SIVA Workflow...');
    
    results.initialModel = theoryModel;
    results.initialMetrics = initialMetrics;
    
    % Check Mismatch Criteria
    freq_error = abs(theoryModel.fn - idModel.fn) / theoryModel.fn * 100;
    fprintf('[SIVA] Freq Error: %.2f%%, RMSE: %.4f\n', freq_error, initialMetrics.rmse);
    
    if freq_error > config.siva.freq_error_threshold || initialMetrics.rmse > config.siva.rmse_threshold
        disp('[SIVA] STATUS: MISMATCH DETECTED.');
        disp('[SIVA] Adaptation triggered...');
        
        % Update Model (using identified parameters)
        updatedModel = theoryModel;
        updatedModel.k = idModel.k; 
        updatedModel.fn = idModel.fn;
        updatedModel.c = idModel.c;
        
        disp('[SIVA] Revalidating updated model...');
        updatedMetrics = validateModel(updatedModel, data);
        
        results.updatedModel = updatedModel;
        results.updatedMetrics = updatedMetrics;
        results.status = 'UPDATED';
        
        fprintf('[SIVA] Old RMSE: %.4f -> New RMSE: %.4f\n', initialMetrics.rmse, updatedMetrics.rmse);
    else
        disp('[SIVA] STATUS: MODEL VALIDATED. No adaptation needed.');
        results.status = 'VALIDATED';
        results.updatedModel = theoryModel;
        results.updatedMetrics = initialMetrics;
    end
    disp('================================================');
end
