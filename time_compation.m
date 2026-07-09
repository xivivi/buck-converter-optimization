%% ===== 折线图：累计优化时间随迭代次数变化 =====
% 数据来源：本发明专利实验数据（10代实测）
% 绘制时间：2026年7月
clear; clc;

% ========== 1. 实验数据 ==========
% 本发明方法（多代理模型）10代实测数据
time_train = 935.01;   % 初始训练时间 (秒)
time_predict = 36.60;  % 代理模型预测总时间 (10代)
time_sim = 462.55;     % 真实仿真总时间 (10代)
time_total_proposed_10 = time_train + time_predict + time_sim;  % 1439.36秒

% 传统遗传算法（无代理模型）10代估算
time_ga_10 = 1600;     % 传统GA 10代总时间 (秒)

% ========== 2. 外推至80代 ==========
iter = 1:80;   % 迭代次数

% 传统GA：每代时间固定（种群规模50 × 单次仿真3.2秒）
% 10代总时间1600秒 => 每代160秒
per_iter_ga = time_ga_10 / 10;   % 160秒/代
time_ga = per_iter_ga * iter;

% 多代理模型：初始训练成本 + 每代增量（预测+仿真）
% 10代中，除初始训练外，增量总时间 = 1439.36 - 935.01 = 504.35秒
% 平均每代增量 = 50.435秒（假设每代增量恒定）
per_iter_proposed = (time_total_proposed_10 - time_train) / 10;  % 50.435秒/代
time_proposed = time_train + per_iter_proposed * iter;

% ========== 3. 绘制折线图 ==========
figure('Position', [100, 100, 800, 550]);
hold on;

% 绘制两条曲线
plot(iter, time_ga, 'r-', 'LineWidth', 2.5, 'DisplayName', '传统遗传算法');
plot(iter, time_proposed, 'b-', 'LineWidth', 2.5, 'DisplayName', '多代理模型');


% 标注80代节省百分比
% saving_80 = (time_ga(end) - time_proposed(end)) / time_ga(end) * 100;
% text(80, time_proposed(end) + 200, sprintf('80代节省: %.1f%%', saving_80), ...
%     'FontSize', 12, 'Color', 'k', 'FontWeight', 'bold', ...
%     'HorizontalAlignment', 'center');

% 坐标轴设置
xlabel('迭代次数', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('累计优化时间 / 秒', 'FontSize', 14, 'FontWeight', 'bold');
title('多代理模型与传统遗传算法的累计时间对比', 'FontSize', 15, 'FontWeight', 'bold');
legend('Location', 'northwest', 'FontSize', 12, 'Box', 'off');
grid on;
set(gca, 'GridLineStyle', '--', 'GridAlpha', 0.3, 'FontSize', 12);
xlim([0, 85]);
ylim([0, max(time_ga) * 1.1]);

% 添加背景底色（可选）
ax = gca;
ax.Color = [0.98, 0.98, 0.98];

hold off;

% ========== 4. 保存图片 ==========
saveas(gcf, '累计时间对比折线图.png');
exportgraphics(gcf, '累计时间对比折线图.pdf', 'ContentType', 'vector', 'Resolution', 600);
fprintf('图形已保存为：累计时间对比折线图.png 和 .pdf\n');

% ========== 5. 打印关键数据 ==========
fprintf('\n========== 数据汇总 ==========\n');
fprintf('迭代10代：\n');
fprintf('  传统GA累计时间: %.1f秒\n', time_ga(10));
fprintf('  本发明方法累计时间: %.1f秒\n', time_proposed(10));
fprintf('  节省时间: %.1f秒 (%.1f%%)\n', time_ga(10)-time_proposed(10), ...
    (time_ga(10)-time_proposed(10))/time_ga(10)*100);
fprintf('\n迭代80代：\n');
fprintf('  传统GA累计时间: %.1f秒\n', time_ga(end));
fprintf('  本发明方法累计时间: %.1f秒\n', time_proposed(end));
fprintf('  节省时间: %.1f秒 (%.1f%%)\n', time_ga(end)-time_proposed(end), ...
    (time_ga(end)-time_proposed(end))/time_ga(end)*100);