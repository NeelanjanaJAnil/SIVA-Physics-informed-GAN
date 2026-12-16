function plotModelComparison(data, metrics_initial, metrics_updated)
    % plotModelComparison - Plots experimental vs modeled acceleration
    figure('Name', 'Model Comparison');
    plot(data.t, data.acceleration, 'k', 'DisplayName', 'Experimental'); hold on;
    plot(data.t, metrics_initial.a_sim, 'b--', 'DisplayName', 'Theoretical');
    if nargin > 2 && ~isempty(metrics_updated)
        plot(data.t, metrics_updated.a_sim, 'r-', 'DisplayName', 'Updated');
    end
    title('Model Comparison'); xlabel('Time (s)'); ylabel('Acceleration (m/s^2)');
    legend; grid on;
end
