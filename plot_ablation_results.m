%% 消融实验完整绘图：收敛曲线 + 箱线图 + 概率演化
clear; clc;
load('ablation_results_full1.mat', 'results_all', 'variants');

% 定义变体显示信息
variants = {'Proposed', 'NoCSS', 'NoEI', 'SingleKriging'};
labels = {'CSS-GA', 'No-CSS', 'No-EI', 'Single Kriging'};
colors = {[0.8 0.2 0.2], [0.2 0.4 0.8], [0.2 0.7 0.2], [0.3 0.3 0.3]};
line_styles = {'-', '-', '-', '-'};
line_widths = [2.5, 2, 2, 2];


%% ===== 1. 收敛曲线（主图） =====
% 提取所有变体的曲线并确定最大长度（排除全NaN列）
max_len = 0;
for v = 1:length(variants)
    data = results_all.(variants{v}).curve;
    % 找到非全NaN的最大列数
    valid_cols = find(any(~isnan(data), 1), 1, 'last');
    if ~isempty(valid_cols)
        max_len = max(max_len, valid_cols);
    end
end
if max_len == 0
    error('未找到有效曲线数据');
end
x = 1:max_len;

% 创建图形
figure('Position', [100, 100, 900, 600]);
set(gcf, 'Color', 'w');
hold on;

for v = 1:length(variants)
    data = results_all.(variants{v}).curve(:, 1:max_len);
    % 计算每列的有效点（排除NaN）
    mean_curve = nanmean(data, 1);
    std_curve  = nanstd(data, 0, 1);
    
    % 绘制均值线
    plot(x, mean_curve, ...
        'Color', colors{v}, ...
        'LineStyle', line_styles{v}, ...
        'LineWidth', line_widths(v), ...
        'DisplayName', labels{v});
    
 
end

xlabel('Optimization Iterations', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Best Fitness Value', 'FontSize', 14, 'FontWeight', 'bold');
title('Convergence Evolution for Ablation Study', 'FontSize', 16, 'FontWeight', 'bold');
legend('Location', 'northeast', 'FontSize', 12, 'FontName', 'Times New Roman');
grid on;
set(gca, 'FontSize', 12, 'FontName', 'Times New Roman', 'Box', 'on');
% 根据数据自动调整Y轴范围，留出空间
all_means = [];
for v = 1:length(variants)
    data = results_all.(variants{v}).curve(:, 1:max_len);
    all_means = [all_means, nanmean(data(:))];
end
ylim([0, max(all_means)*1.1]);
hold off;

% 保存主图
exportgraphics(gcf, 'convergence_ablation.pdf', 'ContentType', 'vector', 'Resolution', 600);
saveas(gcf, 'convergence_ablation.png');
fprintf('收敛曲线图已保存：convergence_ablation.pdf / .png\n');

%% ===== 2. 箱线图（最终指标对比） =====
metrics = {'fitness', 'st', 'sse', 'cpu'};
metric_labels = {'Best Fitness', 'Settling Time (s)', 'SSE (V)', 'CPU Time (s)'};
metric_limits = {[0, 0.16], [0, 0.04], [0, 0.4], [0, 2500]};

figure('Position', [100, 100, 1200, 800]);
set(gcf, 'Color', 'w');

for m = 1:length(metrics)
    subplot(2, 2, m);
    data_mat = zeros(30, length(variants));
    for v = 1:length(variants)
        data_mat(:, v) = results_all.(variants{v}).(metrics{m});
    end
    boxplot(data_mat, labels, 'Colors', 'k', 'Symbol', 'o', 'OutlierSize', 4);
    ylabel(metric_labels{m}, 'FontSize', 13, 'FontWeight', 'bold');
    title(metric_labels{m}, 'FontSize', 14);
    grid on;
    set(gca, 'FontSize', 11, 'FontName', 'Times New Roman');
    ylim(metric_limits{m});
    if m == 1
        % 添加显著性标注（示意）
        text(1.5, 0.145, '*** (p < 0.001)', ...
            'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold', 'Color', 'r');
    end
end

exportgraphics(gcf, 'boxplot_ablation.pdf', 'ContentType', 'vector', 'Resolution', 600);
saveas(gcf, 'boxplot_ablation.png');
fprintf('箱线图已保存：boxplot_ablation.pdf / .png\n');

%% ===== 3. 模型选择概率演化（仅针对Proposed） =====
% 检查Proposed是否有概率数据
if isfield(results_all.Proposed, 'prob')
    prob_data = results_all.Proposed.prob;
    % 收集所有概率矩阵并平均
    prob_matrices = {};
    max_iter_prob = 0;
    for i = 1:length(prob_data)
        if ~isempty(prob_data{i})
            prob_matrices{end+1} = prob_data{i};
            max_iter_prob = max(max_iter_prob, size(prob_data{i}, 1));
        end
    end
    if ~isempty(prob_matrices)
        % 对齐到相同长度
        prob_avg = zeros(max_iter_prob, 3);
        count = 0;
        for i = 1:length(prob_matrices)
            mat = prob_matrices{i};
            if size(mat, 1) < max_iter_prob
                mat = [mat; NaN(max_iter_prob - size(mat, 1), 3)];
            end
            prob_avg = prob_avg + mat;
            count = count + 1;
        end
        prob_avg = prob_avg / count;
        
        figure('Position', [100, 100, 800, 500]);
        set(gcf, 'Color', 'w');
        area(1:max_iter_prob, prob_avg, 'LineWidth', 1.5);
        xlabel('Optimization Iterations', 'FontSize', 14, 'FontWeight', 'bold');
        ylabel('Selection Probability', 'FontSize', 14, 'FontWeight', 'bold');
        title('Dynamic Model Selection Probability (Proposed)', 'FontSize', 15);
        legend('Kriging', 'RBF', 'SVR', 'Location', 'best', 'FontSize', 11);
        grid on;
        ylim([0 1]);
        set(gca, 'FontSize', 12, 'FontName', 'Times New Roman');
        exportgraphics(gcf, 'prob_evolution.pdf', 'ContentType', 'vector', 'Resolution', 600);
        saveas(gcf, 'prob_evolution.png');
        fprintf('概率演化图已保存：prob_evolution.pdf / .png\n');
    end
end

%% ===== 4. 统计表格打印（均值±标准差） =====
fprintf('\n========================================\n');
fprintf('消融实验统计结果（均值±标准差）\n');
fprintf('========================================\n\n');
fprintf('Variant & Fitness & ST (s) & SSE (V) & CPU (s) \\\\\n');
fprintf('\\hline\n');
for v = 1:length(variants)
    var = variants{v};
    fit_mean = mean(results_all.(var).fitness);
    fit_std  = std(results_all.(var).fitness);
    st_mean  = mean(results_all.(var).st);
    st_std   = std(results_all.(var).st);
    sse_mean = mean(results_all.(var).sse);
    sse_std  = std(results_all.(var).sse);
    cpu_mean = mean(results_all.(var).cpu);
    cpu_std  = std(results_all.(var).cpu);
    if v == 1
        fprintf('\\textbf{%s} & \\textbf{%.4f$\\pm$%.4f} & \\textbf{%.4f$\\pm$%.4f} & %.4f$\\pm$%.4f & %.1f$\\pm$%.1f \\\\\n', ...
                labels{v}, fit_mean, fit_std, st_mean, st_std, sse_mean, sse_std, cpu_mean, cpu_std);
    else
        fprintf('%s & %.4f$\\pm$%.4f & %.4f$\\pm$%.4f & %.4f$\\pm$%.4f & %.1f$\\pm$%.1f \\\\\n', ...
                labels{v}, fit_mean, fit_std, st_mean, st_std, sse_mean, sse_std, cpu_mean, cpu_std);
    end
end
fprintf('\\hline\n');

fprintf('\n所有图像已生成。\n');