% 拉丁超立方采样 + 仿真性能评估
clear; clc; close all;

% 参数范围
lam_min = 10;   lam_max = 200;      % λ 范围
gamma_min = 0.2; gamma_max = 0.9;   % γ 范围
h_min = 0.005;  h_max = 0.1; 
% 采样数量
N = 800;

% 生成 LHS 样本
rng(42); % 可重复性
X = lhsdesign(N, 3);
lam_vec = lam_min + (lam_max - lam_min) * X(:,1);
gamma_vec = gamma_min + (gamma_max - gamma_min) * X(:,2);
h_vec = h_min + (h_max - h_min) * X(:,3);
% 预分配结果
results = table('Size', [N,6], ...
    'VariableTypes', {'double','double','double','double','double','double'}, ...
    'VariableNames', {'lam','gamma','h','ST','SSE','ITAE'});

% 创建 SimulationInput 数组
simInputs = Simulink.SimulationInput.empty;
for i = 1:N
    simInputs(i) = Simulink.SimulationInput('Buck_NTSMC_Base_Optimized'); % 替换为你的模型名
    simInputs(i) = simInputs(i).setBlockParameter('Buck_NTSMC_Base_Optimized/lam_in', 'Value', num2str(lam_vec(i)));
    simInputs(i) = simInputs(i).setBlockParameter('Buck_NTSMC_Base_Optimized/gamma_in', 'Value', num2str(gamma_vec(i)));
    simInputs(i) = simInputs(i).setBlockParameter('Buck_NTSMC_Base_Optimized/h_in', 'Value', num2str(h_vec(i)));
    % 可以设置仿真时长
    simInputs(i) = simInputs(i).setModelParameter('StopTime', '0.3 ');
end


% 普通循环仿真
for i = 1:N
    out = sim(simInputs(i));
    t = out.simout.time(:);
    vol = out.simout.signals.values(:);   
    settleTime = max(t);  % 根据你的 evaluation 函数调整
    [ST, SSE, ITAE] = evaluation1(15, 0.02, settleTime, t, vol);
    results.lam(i) = lam_vec(i);
    results.gamma(i) = gamma_vec(i);
    results.h(i) = h_vec(i);
    results.ST(i) = ST;
    results.SSE(i) = SSE;
    results.ITAE(i) = ITAE;
    fprintf('i=%3d: lam=%.2f, gamma=%.2f ,h=%.4f -> ST=%.6f s, SSE=%.6f V, ITAE=%.6f %%\n', ...
            i, lam_vec(i), gamma_vec(i), h_vec(i), ST, SSE, ITAE);
    if mod(i,50)==0, fprintf('已完成 %d/%d\n',i,N); end
end

% 保存结果
save('LHS_800_results2.mat', 'results');
writetable(results, 'LHS_400_results1.csv');