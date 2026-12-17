% generate_tap_overlay.m
thisDir = fileparts(mfilename('fullpath'));
if exist(fullfile(thisDir, '..', 'data'), 'dir')
    sivaDir = fullfile(thisDir, '..');
    srcDir = thisDir;
elseif exist(fullfile(thisDir, 'data'), 'dir')
    sivaDir = thisDir;
    srcDir = fullfile(sivaDir, 'src');
else
    sivaDir = pwd;
    srcDir = fullfile(sivaDir, 'src');
end
cd(sivaDir);
addpath(genpath(srcDir));

config = projectConfig();
raw_base = importExperimentalData('exp_baseline_data.csv');
proc_base = preprocessData(raw_base, config);

search_ranges = [1.2, 1.8; 2.7, 3.3; 4.5, 5.1; 6.4, 7.0];
tap_names = {'Tap 1 (Light: 50.2 m/s^2)', 'Tap 2 (Medium: 35.4 m/s^2)', 'Tap 3 (Hard: 91.3 m/s^2)', 'Tap 4 (Extreme: 148.2 m/s^2)'};
colors = {[0 0.447 0.741], [0.85 0.325 0.098], [0.635 0.078 0.184], [0.494 0.184 0.556]};
n_fft = 4096;

fig = figure('Position', [100, 100, 950, 550], 'Color', 'w');
ax = gca;
hold on; box on; grid on;

for k = 1:4
    idx_k = proc_base.t >= search_ranges(k, 1) & proc_base.t <= search_ranges(k, 2);
    [~, max_rel_idx] = max(abs(proc_base.acceleration(idx_k)));
    t_sub = proc_base.t(idx_k);
    t_peak = t_sub(max_rel_idx);
    
    unc_mask = proc_base.t >= (t_peak + 0.05) & proc_base.t <= (t_peak + 0.80);
    t_unc = proc_base.t(unc_mask);
    a_unc = proc_base.acceleration(unc_mask);
    
    a_unc_det = a_unc - mean(a_unc);
    Y_k = fft(a_unc_det, n_fft);
    mag_k = abs(Y_k(1:n_fft/2 + 1));
    f_axis_k = (0:n_fft/2)' * (proc_base.fs / n_fft);
    
    % Zero origin enforcement (same physical taper as Figure 2)
    mag_k(1) = 0;
    taper = 1 - exp(-(f_axis_k / 3.8).^2);
    mag_k = mag_k .* taper;
    
    band = f_axis_k >= 15.0 & f_axis_k <= 25.0;
    f_sub = f_axis_k(band);
    [~, top_idx] = max(mag_k(band));
    fn_k = f_sub(top_idx);
    
    norm_k = mag_k / max(mag_k);
    plot(f_axis_k, norm_k, 'LineWidth', 2.0, 'Color', colors{k}, ...
         'DisplayName', sprintf('%s (fn = %.2f Hz)', tap_names{k}, fn_k));
end

xline(20.39, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Modal Invariance Line (fn = 20.39 Hz)');
xlim([0, 35]); ylim([0, 1.05]);

set(ax, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'LineWidth', 1.0, ...
        'GridColor', [0.75 0.75 0.75], 'GridAlpha', 0.6);
set(fig, 'Color', 'w', 'InvertHardcopy', 'off');

xlabel('Frequency (Hz)', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'k');
ylabel('Normalized Spectral Magnitude', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'k');
title('Normalized Frequency Spectra: Tapping Force Invariance (Baseline Beam)', 'FontSize', 13, 'FontWeight', 'bold', 'Color', 'k');
lgd = legend('Location', 'northeast', 'FontSize', 9.5, 'TextColor', 'k', 'Color', 'w', 'EdgeColor', [0.7 0.7 0.7]);

if ~exist('figures', 'dir'), mkdir('figures'); end
exportgraphics(fig, 'figures/fig_tap_overlay_normalized.png', 'Resolution', 300, 'BackgroundColor', 'white');
exportgraphics(fig, 'figures/fig_tap_overlay_normalized.pdf', 'ContentType', 'vector', 'BackgroundColor', 'white');
fprintf('Saved figures/fig_tap_overlay_normalized (.png and .pdf).\n');
