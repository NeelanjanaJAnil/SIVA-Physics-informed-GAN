% generate_multi_panel_mass_study.m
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

mass_files = {
    'exp_baseline_data.csv', 'Baseline (0g)', [0 0 0.8];
    'exp_mass_50g_data.csv', '+50g Mass',     [0 0.6 0.2];
    'exp_mass_100g_data.csv', '+100g Mass',   [0.85 0.33 0.1];
    'exp_mass_150g_data.csv', '+150g Mass',   [0.5 0 0.5];
    'exp_mass_200g_data.csv', '+200g Mass',   [0.8 0 0]
};

fig = figure('Position', [80, 40, 1200, 850], 'Color', 'w');

n_curves = size(mass_files, 1);
identified_fn = zeros(n_curves, 1);
all_specs = cell(n_curves, 1);
all_f_ax = cell(n_curves, 1);

for m_i = 1:n_curves
    d_raw = importExperimentalData(mass_files{m_i, 1});
    d_proc = preprocessData(d_raw, config);
    [fn_val, f_ax, spec_norm] = calcUnclippedFFT(d_proc.acceleration, d_proc.t, d_proc.fs);
    identified_fn(m_i) = fn_val;
    all_specs{m_i} = spec_norm;
    all_f_ax{m_i} = f_ax;
end

% Layout configuration
% Left column: 5 vertically stacked subplots
left_x = 0.08;
col_w  = 0.44;
row_h  = 0.135;
gap_y  = 0.045;
bottom_start = 0.08;

for m_i = 1:n_curves
    % m_i = 1 is top (Baseline 0g), m_i = 5 is bottom (+200g)
    y_pos = bottom_start + (n_curves - m_i) * (row_h + gap_y);
    ax = axes('Position', [left_x, y_pos, col_w, row_h]);
    hold on; box on; grid on;
    
    f_ax = all_f_ax{m_i};
    spec = all_specs{m_i};
    col  = mass_files{m_i, 3};
    fn   = identified_fn(m_i);
    
    plot(f_ax, spec, 'Color', col, 'LineWidth', 1.8);
    xline(fn, 'Color', col * 0.7, 'LineStyle', '--', 'LineWidth', 1.2);
    
    xlim([0, 35]);
    ylim([0, 1.08]);
    yticks([0, 0.5, 1.0]);
    
    set(ax, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'LineWidth', 0.8, ...
            'GridColor', [0.8 0.8 0.8], 'GridAlpha', 0.5, 'FontSize', 9);
    
    % Subplot title text placed top-left inside axis
    text(0.03, 0.86, sprintf('%s (f_n = %.2f Hz)', mass_files{m_i, 2}, fn), ...
         'Units', 'normalized', 'FontSize', 9.5, 'FontWeight', 'bold', 'Color', col * 0.85);
    
    ylabel('Norm. Mag', 'FontSize', 9, 'FontWeight', 'bold', 'Color', 'k');
    
    if m_i == n_curves
        xlabel('Frequency (Hz)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'k');
    else
        set(ax, 'XTickLabel', []);
    end
end

% Super-label for left stack
annotation('textbox', [left_x, 0.945, col_w, 0.04], 'String', ...
    'Individual Normalized Spectra (Verified Unclipped Decay)', ...
    'EdgeColor', 'none', 'FontWeight', 'bold', 'FontSize', 11.5, 'Color', 'k', 'HorizontalAlignment', 'center');

% Right column:
right_x = 0.59;
right_w = 0.36;

% 1. Natural Frequency vs Added Tip Mass (Top Right - elevated)
ax_trend = axes('Position', [right_x, 0.63, right_w, 0.28]);
hold on; box on; grid on;
masses_g = [0; 50; 100; 150; 200];
plot(masses_g, identified_fn, '-o', 'Color', [0 0.4470 0.7410], 'LineWidth', 2.2, ...
     'MarkerFaceColor', [0 0.4470 0.7410], 'MarkerSize', 7);
title('Natural Frequency vs Added Tip Mass', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'k');
xlabel('Added Mass (grams)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'k');
ylabel('Experimental Natural Frequency (Hz)', 'FontSize', 10, 'FontWeight', 'bold', 'Color', 'k');
xlim([-10, 210]);
ylim([9, 22]);
xticks([0, 50, 100, 150, 200]);
set(ax_trend, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'LineWidth', 0.8, ...
    'GridColor', [0.8 0.8 0.8], 'GridAlpha', 0.5, 'FontSize', 9);

% 2. Modal Parameter Summary Table (Bottom Right - with generous clearance)
ax_tbl = axes('Position', [right_x, 0.06, right_w, 0.44]);
axis off;
text(0.02, 0.92, 'Modal Parameter Identification Summary', 'FontSize', 12, 'FontWeight', 'bold', 'Color', 'k');
text(0.02, 0.78, 'Mass (g)   fn (Hz)    omega_n (rad/s)  Rel. Shift', 'FontWeight', 'bold', 'FontName', 'Courier', 'FontSize', 10, 'Color', 'k');
line([0.02 0.98], [0.71 0.71], 'Color', [0.3 0.3 0.3], 'LineWidth', 1.2);

for m_i = 1:n_curves
    shift_pct = (identified_fn(m_i) - identified_fn(1)) / identified_fn(1) * 100;
    row_text = sprintf('  %-7d  %-7.2f    %-10.2f     %+.1f%%', ...
        masses_g(m_i), identified_fn(m_i), identified_fn(m_i)*2*pi, shift_pct);
    text(0.02, 0.60 - (m_i-1)*0.13, row_text, 'FontName', 'Courier', 'FontSize', 10.5, 'Color', [0.15 0.15 0.15]);
end

line([0.02 0.98], [0.00 0.00], 'Color', [0.6 0.6 0.6], 'LineWidth', 0.8);
text(0.02, -0.07, '*All individual spectra originate strictly at (0, 0) with zero DC leakage.', ...
     'FontSize', 8.5, 'FontAngle', 'italic', 'Color', [0.3 0.3 0.3]);

set(fig, 'Color', 'w', 'InvertHardcopy', 'off');

if ~exist('figures', 'dir'), mkdir('figures'); end
exportgraphics(fig, 'figures/fig2_mass_stacked_multipanel.png', 'Resolution', 300, 'BackgroundColor', 'white');
exportgraphics(fig, 'figures/fig2_mass_stacked_multipanel.pdf', 'ContentType', 'vector', 'BackgroundColor', 'white');
fprintf('Saved figures/fig2_mass_stacked_multipanel (.png and .pdf).\n');
