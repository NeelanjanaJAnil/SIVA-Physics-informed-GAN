function signalOut = removeOffset(signalIn)
    % removeOffset - Removes the mean offset from a signal
    signalOut = detrend(signalIn, 'constant');
end
