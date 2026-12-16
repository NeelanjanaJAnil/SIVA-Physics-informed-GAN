function plotExperimentalData(data)
    % plotExperimentalData - Plots force and acceleration
    figure('Name', 'Experimental Data');
    subplot(2,1,1);
    plot(data.t, data.force);
    title('Input Force'); xlabel('Time (s)'); ylabel('Force (N)');
    
    subplot(2,1,2);
    plot(data.t, data.acceleration);
    title('Acceleration'); xlabel('Time (s)'); ylabel('Acceleration (m/s^2)');
end
