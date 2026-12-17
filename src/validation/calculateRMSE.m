function rmse = calculateRMSE(y_true, y_pred)
    % calculateRMSE - Calculates Root Mean Square Error
    rmse = sqrt(mean((y_true - y_pred).^2));
end
