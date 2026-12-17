function data = parseSerialData(serialString)
    % parseSerialData - Parses a comma-separated string from Arduino
    vals = sscanf(serialString, '%f,%f,%f');
    if length(vals) == 3
        data.t = vals(1);
        data.force = vals(2);
        data.acceleration = vals(3);
    else
        data = [];
    end
end
