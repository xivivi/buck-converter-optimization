%% 提取每条曲线的适应度数值并在工作区显示
clear; clc;

% ========== 1. 加载数据 ==========
if ~exist('metaheuristic_comparison_curves1.mat', 'file')
    error('未找到数据文件 metaheuristic_comparison_curves.mat');
end
load('metaheuristic_comparison_curves2.mat', 'algorithms', 'all_curves');

num_algs = length(algorithms);
max_iter = size(all_curves{1}, 2);

% ========== 2. 计算每代适应度的均值和标准差 ==========
mean_curves = zeros(num_algs, max_iter);
std_curves  = zeros(num_algs, max_iter);
raw_data_cell = cell(num_algs, 1);  % 保存每次运行的原始曲线

for i = 1:num_algs
    data = all_curves{i};
    valid_rows = all(~isnan(data), 2);
    if sum(valid_rows) == 0
        warning('算法 %s 无有效数据', algorithms{i});
        continue;
    end
    valid_data = data(valid_rows, :);
    mean_curves(i, :) = mean(valid_data, 1);
    std_curves(i, :)  = std(valid_data, 0, 1);
    raw_data_cell{i} = valid_data;   % 保存每次运行的完整曲线
end

% ========== 3. 将结果赋值给工作区变量（可直接双击查看） ==========
% 变量说明：
%   mean_curves : 每个算法每代的均值 (num_algs × max_iter)
%   std_curves  : 每个算法每代的标准差 (num_algs × max_iter)
%   raw_data_cell : 每个算法每次运行的完整曲线 (cell, 每个元素为 runs × max_iter)
%   final_means : 每个算法最后一代的均值
%   final_stds  : 每个算法最后一代的标准差

final_means = mean_curves(:, end);
final_stds  = std_curves(:, end);

% ========== 4. 在命令窗口打印每个算法的完整数据 ==========
fprintf('\n========== 各算法每代适应度均值（%d代） ==========\n', max_iter);
fprintf('迭代\\算法');
for a = 1:num_algs
    fprintf(' & %s', algorithms{a});
end
fprintf(' \\\\\n');

for iter = 1:max_iter
    fprintf('%d', iter);
    for a = 1:num_algs
        fprintf(' & %.6f', mean_curves(a, iter));
    end
    fprintf(' \\\\\n');
end

% ========== 5. 打印最终代统计 ==========
fprintf('\n========== 最终代适应度 (第 %d 代) ==========\n', max_iter);
fprintf('%-6s & %-12s & %-12s\n', '算法', '均值', '标准差');
for i = 1:num_algs
    fprintf('%-6s & %.6f & %.6f\n', algorithms{i}, final_means(i), final_stds(i));
end

% ========== 6. 打印每个算法每次运行的完整曲线（若运行次数不多） ==========
fprintf('\n========== 每个算法每次运行的完整适应度曲线 ==========\n');
for i = 1:num_algs
    fprintf('\n算法 %s 的原始曲线 (每次运行一行):\n', algorithms{i});
    if ~isempty(raw_data_cell{i})
        disp(raw_data_cell{i});
    else
        fprintf('无有效数据\n');
    end
end

% ========== 7. 将数据以表格形式保存到工作区（方便查看） ==========
% 创建表，每列为一个算法
T_mean = array2table(mean_curves', 'VariableNames', algorithms);
T_std  = array2table(std_curves', 'VariableNames', algorithms);
% 添加迭代次数列
T_mean.Iteration = (1:max_iter)';
T_std.Iteration  = (1:max_iter)';

% 将表格赋值到工作区
assignin('base', 'T_mean', T_mean);
assignin('base', 'T_std', T_std);
assignin('base', 'mean_curves', mean_curves);
assignin('base', 'std_curves', std_curves);
assignin('base', 'raw_data_cell', raw_data_cell);

fprintf('\n数据已保存在工作区变量：\n');
fprintf('  T_mean      - 每代均值表格 (迭代次数 × 算法)\n');
fprintf('  T_std       - 每代标准差表格\n');
fprintf('  mean_curves - 均值矩阵 (算法 × 迭代)\n');
fprintf('  std_curves  - 标准差矩阵\n');
fprintf('  raw_data_cell - 每次运行的原始曲线 (cell数组)\n');