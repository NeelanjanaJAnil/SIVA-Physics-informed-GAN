function plotFFT(data)
    % plotFFT - Plots Frequency Spectrum
    N = length(data.t);
    f_axis = (0:N-1)*(data.fs/N);
    A_fft = abs(fft(data.acceleration));
    
    figure('Name', 'FFT');
    plot(f_axis(1:floor(N/2)), A_fft(1:floor(N/2)), 'k');
    title('Frequency Spectrum'); xlabel('Frequency (Hz)'); ylabel('Magnitude');
    xlim([0 50]); grid on;
end
