%% 绘制收敛曲线（仅均值，无阴影）
% 使用已保存的数据文件 metaheuristic_comparison_curves.mat
clear; clc;

% ========== 1. 加载数据 ==========
if ~exist('metaheuristic_comparison_curves.mat', 'file')
    error('未找到数据文件 metaheuristic_comparison_curves.mat，请先运行对比实验生成该文件。');
end
load('metaheuristic_comparison_curves.mat', 'algorithms', 'all_curves');

% 检查数据有效性
if isempty(all_curves)
    error('all_curves 为空，请确保实验时保存了每代的收敛曲线。');
end

num_algs = length(algorithms);
max_iter = size(all_curves{1}, 2);  % 假设所有算法的迭代次数相同

% ========== 2. 定义颜色和线型 ==========
% 使用学术风格的配色（色盲友好）
colors = [
    0.8, 0.2, 0.2;   % SOO - 红
    0.2, 0.4, 0.8;   % WAA - 蓝
    0.2, 0.7, 0.2;   % PGA - 绿
    0.8, 0.6, 0.1;   % OOA - 金
    0.5, 0.2, 0.6;   % GSO - 紫
    0.3, 0.3, 0.3;   % GA - 灰
];
% 如果算法数量超过6，循环使用颜色
if num_algs > size(colors,1)
    colors = lines(num_algs);  % 使用MATLAB默认颜色
end

% 线型（可选：实线、虚线等，这里统一使用实线）
line_styles = {'-', '-', '-', '-', '-', '-'};  % 可根据需要扩展

% ========== 3. 绘制收敛曲线 ==========
figure('Position', [100, 100, 850, 600]);
hold on;

for i = 1:num_algs
    curve_data = all_curves{i};
    % 排除全为NaN的行（无效运行）
    valid_rows = all(~isnan(curve_data), 2);
    if sum(valid_rows) < 2
        warning('算法 %s 的有效曲线不足2条，跳过绘制', algorithms{i});
        continue;
    end
    % 计算均值
    mean_curve = mean(curve_data(valid_rows, :), 1);
    x = 1:max_iter;
    
    % 确定线型
    style = line_styles{mod(i-1, length(line_styles)) + 1};
    plot(x, mean_curve, 'Color', colors(i, :), ...
         'LineStyle', style, 'LineWidth', 2.5, ...
         'DisplayName', algorithms{i});
end

% ========== 4. 图形美化 ==========
xlabel('Iteration', 'FontSize', 14, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
ylabel('Best Fitness', 'FontSize', 14, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
title('Convergence Comparison of Metaheuristic Algorithms', ...
      'FontSize', 16, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
legend('Location', 'northeast', 'FontSize', 11, 'FontName', 'Times New Roman');
grid on;
set(gca, 'FontSize', 12, 'FontName', 'Times New Roman', 'Box', 'on');

% 自动调整纵坐标范围（留出10%余量）
all_means = [];
for i = 1:num_algs
    curve_data = all_curves{i};
    valid_rows = all(~isnan(curve_data), 2);
    if sum(valid_rows) > 0
        all_means = [all_means, mean(curve_data(valid_rows, :), 'all')];
    end
end
if ~isempty(all_means)
    y_max = max(all_means) * 1.1 + 0.01;
    y_min = 0;
    ylim([y_min, y_max]);
end

hold off;

% ========== 5. 保存图片 ==========
exportgraphics(gcf, 'ConvergenceCurves_NoShade.pdf', 'ContentType', 'vector', 'Resolution', 600);
saveas(gcf, 'ConvergenceCurves_NoShade.png');
fprintf('收敛曲线已保存为 ConvergenceCurves_NoShade.pdf 和 ConvergenceCurves_NoShade.png\n');