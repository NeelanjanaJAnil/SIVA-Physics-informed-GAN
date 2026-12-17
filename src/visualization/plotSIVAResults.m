function plotSIVAResults(data, tMod, idMod, sivaRes, robRes, config)
    % plotSIVAResults - Creates comprehensive dashboard plots for reporting
    
    f = figure('Name', 'SIVA Results Dashboard', 'Position', [100, 100, 1200, 800]);
    
    % 1. Input Force
    subplot(2,3,1);
    plot(data.t, data.force, 'LineWidth', 1.2);
    title('Experimental Input Force'); xlabel('Time (s)'); ylabel('Force (N)');
    grid on;
    
    % 2. Acceleration Comparison
    subplot(2,3,2);
    plot(data.t, data.acceleration, 'k', 'DisplayName', 'Experimental', 'LineWidth', 1); hold on;
    plot(data.t, sivaRes.initialMetrics.a_sim, 'b--', 'DisplayName', 'Theoretical Model', 'LineWidth', 1);
    if strcmp(sivaRes.status, 'UPDATED')
        plot(data.t, sivaRes.updatedMetrics.a_sim, 'r-', 'DisplayName', 'Updated Model', 'LineWidth', 1.2);
    end
    title('Time-Domain Acceleration Response'); xlabel('Time (s)'); ylabel('Acceleration (m/s^2)');
    legend('Location', 'best'); grid on;
    
    % 3. Frequency Spectrum
    subplot(2,3,3);
    N = length(data.t);
    f_axis = (0:N-1)*(data.fs/N);
    A_fft = abs(fft(data.acceleration));
    plot(f_axis(1:floor(N/2)), A_fft(1:floor(N/2)), 'k', 'LineWidth', 1.2);
    xline(tMod.fn, 'b--', 'Theoretical fn', 'LineWidth', 1.5);
    xline(idMod.fn, 'r--', 'Identified fn', 'LineWidth', 1.5);
    title('Frequency Spectrum (FFT)'); xlabel('Frequency (Hz)'); ylabel('Magnitude');
    xlim([0 50]); grid on;
    
    % 4. Residuals (Error)
    subplot(2,3,4);
    err_initial = data.acceleration - sivaRes.initialMetrics.a_sim;
    plot(data.t, err_initial, 'b', 'DisplayName', 'Error (Theoretical)'); hold on;
    if strcmp(sivaRes.status, 'UPDATED')
        err_upd = data.acceleration - sivaRes.updatedMetrics.a_sim;
        plot(data.t, err_upd, 'r', 'DisplayName', 'Error (Updated)');
    end
    title('Simulation Residuals'); xlabel('Time (s)'); ylabel('Error (m/s^2)');
    legend('Location', 'best'); grid on;
    
    % 5. Robustness Analysis
    subplot(2,3,5);
    plot(robRes.noiseLevels * 100, robRes.fn, '-ok', 'MarkerFaceColor', 'k');
    title('Robustness: fn vs Measurement Noise'); xlabel('Added Noise (% of Variance)'); ylabel('Identified fn (Hz)');
    grid on;
    
    % 6. Parameter Summary Table
    subplot(2,3,6);
    axis off;
    text(0.1, 0.9, 'SIVA Summary Table', 'FontWeight', 'bold', 'FontSize', 12);
    
    t1 = sprintf('Theoretical fn: %.2f Hz', tMod.fn);
    t2 = sprintf('Identified fn: %.2f Hz', idMod.fn);
    t3 = sprintf('Initial RMSE: %.4f', sivaRes.initialMetrics.rmse);
    
    if strcmp(sivaRes.status, 'UPDATED')
        t4 = sprintf('Updated RMSE: %.4f', sivaRes.updatedMetrics.rmse);
        t5 = sprintf('SIVA Status: UPDATED');
    else
        t4 = 'Updated RMSE: N/A';
        t5 = sprintf('SIVA Status: VALIDATED');
    end
    
    text(0.1, 0.7, t1, 'FontSize', 10);
    text(0.1, 0.6, t2, 'FontSize', 10);
    text(0.1, 0.5, t3, 'FontSize', 10);
    text(0.1, 0.4, t4, 'FontSize', 10, 'Color', 'r');
    text(0.1, 0.2, t5, 'FontSize', 12, 'FontWeight', 'bold');
end
