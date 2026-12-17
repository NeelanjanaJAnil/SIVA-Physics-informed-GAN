function robResults = parameterUncertainty(baseModel, data)
    % parameterUncertainty - Evaluates RMSE change for +/- 10% mass uncertainty
    disp('[ROBUSTNESS] Running parameter uncertainty analysis...');
    
    m_variations = [0.9, 1.0, 1.1] * baseModel.m;
    
    for i = 1:length(m_variations)
        testModel = baseModel;
        testModel.m = m_variations(i);
        testModel.wn = sqrt(testModel.k / testModel.m);
        testModel.fn = testModel.wn / (2*pi);
        
        metrics = validateModel(testModel, data);
        robResults.rmse(i) = metrics.rmse;
    end
end
