function mae = calculateMAE(y_true, y_pred)
    % calculateMAE - Calculates Mean Absolute Error
    mae = mean(abs(y_true - y_pred));
end
