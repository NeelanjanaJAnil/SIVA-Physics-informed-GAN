function [f_axis, mag] = calcFFT(signal, fs)
    % calcFFT - Computes single-sided FFT magnitude spectrum
    signal = signal(:);
    N = length(signal);
    sig_detrend = signal - mean(signal);
    Y = fft(sig_detrend);
    mag_full = abs(Y);
    halfN = floor(N/2);
    mag = mag_full(1:halfN);
    f_axis = (0:halfN-1)' * (fs / N);
end
