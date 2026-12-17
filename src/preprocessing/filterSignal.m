function signalOut = filterSignal(signalIn, fs, fc)
    % filterSignal - Applies a low-pass Butterworth filter
    [b, a_filt] = butter(4, fc / (fs/2), 'low');
    signalOut = filtfilt(b, a_filt, signalIn);
end
