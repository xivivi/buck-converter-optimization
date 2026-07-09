% 初始化工作空间

mdl = 'Buck_NTSMC_Base_Optimized';   % 修改为新的电路模型名称
VRef = 15;
Ns = 500;
PCTvst = 0.02;
%% 参数初始化
pop = 30;
Max_iter = 50;
lb = [100, 0.55, 0.015];   % lam, gamma, h 下限
ub = [300, 0.8, 0.03];     % lam, gamma, h 上限
dim = 3;
item = 1;
popsize = pop;
lenchrom = dim;
pc = 0.4;
pm = 0.05;

load('initial_dataset.mat', 'X', 'Y_st', 'Y_itae', 'Y_sse');
load('fusion_models.mat', 'fusion_models');
load('data_scaling_params.mat', 'x_means', 'x_stds')
if isfield(fusion_models, 'model_selection_probs')
    probs = fusion_models.model_selection_probs;   
else
    probs = [1/3, 1/3, 1/3];
end
X_data = X;  % 确保变量名一致

% 计算训练集标准化坐标和最大距离
X_scaled = (X_data - x_means) ./ x_stds;
fusion_models.X_train_scaled = X_scaled;
if size(X_scaled, 1) > 1
    fusion_models.d_max = max(pdist(X_scaled));
else
    fusion_models.d_max = 1;
end
default_delta = 0.01;
if ~isfield(fusion_models, 'st') || ~isfield(fusion_models.st, 'delta_rbf')
    fusion_models.st.delta_krig = default_delta;
    fusion_models.st.delta_rbf  = default_delta;
    fusion_models.st.delta_svr  = default_delta;
    
    fusion_models.itae.delta_krig = default_delta;
    fusion_models.itae.delta_rbf  = default_delta;
    fusion_models.itae.delta_svr  = default_delta;
    
    fusion_models.sse.delta_krig = default_delta;
    fusion_models.sse.delta_rbf  = default_delta;
    fusion_models.sse.delta_svr  = default_delta;
end
% 构建适应度函数需要的 model_probs 结构体
model_probs.st = probs;
model_probs.itae = probs;
model_probs.sse = probs;
X_data = X;  
% 划分训练集和测试集
cv = cvpartition(size(X_data, 1), 'HoldOut', 0.3);
train_idx = cv.training;
test_idx = cv.test;

X_train = X_data(train_idx, :);
Y_st_train = Y_st(train_idx);
Y_itae_train = Y_itae(train_idx);
Y_sse_train = Y_sse(train_idx);

X_test = X_data(test_idx, :);
Y_st_test = Y_st(test_idx);
Y_itae_test = Y_itae(test_idx);
Y_sse_test = Y_sse(test_idx);

global evaluation_history;
evaluation_history = [];

save('evaluation_history.mat', 'evaluation_history');

fprintf('初始模型评估完成，结果已保存\n'); 

global prob_change_history;
prob_change_history = struct(...
    'generation', [], ...
    'kriging_prob', [], ...
    'rbf_prob', [], ...
    'svr_prob', [], ...
    'st_r2_krig', [], 'st_r2_rbf', [], 'st_r2_svr', [], ...
    'itae_r2_krig', [], 'itae_r2_rbf', [], 'itae_r2_svr', [], ...
    'sse_r2_krig', [], 'sse_r2_rbf', [], 'sse_r2_svr', []);

global time_data;
time_data = struct(...
    'generation', [], ...
    'total_time', [], ...
    'sim_time', [], ...
    'sm_time', [], ...
    'other_time', []);

global selection_prob_history;
selection_prob_history = struct(...
    'generation', [], ...
    'kriging_prob', [], ...
    'rbf_prob', [], ...
    'svr_prob', []);

total_start_time = tic;

global ei_history;
ei_history = struct(...
    'generation', [], ...
    'avg_ei', [], ...
    'max_ei', [], ...
    'num_simulations', []);

exploration_data_EI = [];

if(max(size(ub)) == 1)
   ub = ub.*ones(dim,1);
   lb = lb.*ones(dim,1); 
end
GApop = zeros(popsize, lenchrom);
maxgen = Max_iter;
bound = [lb; ub];

% 适应度权重（ST, ITAE, SSE）
if ~exist('K1','var'), K1=10; end
if ~exist('K2','var'), K2=5; end
if ~exist('K3','var'), K3=20; end

diversity_threshold = 0.1;
errLog = struct('idx', {}, 'lam', {}, 'gamma', {}, 'h', {}, ...
                'ST_real', {}, 'ITAE_real', {}, 'SSE_real', {}, ...
                'fitness_r', {}, 'ei_value', {});

fprintf('正在初始化种群...\n');

for i = 1:popsize
    GApop(i,:) = Code(lenchrom, bound);
end

disp(['初始化染色体',num2str(item)]);
fprintf('开始计算初始适应度...\n');
fprintf('进入初始适应度计算前，fusion_models 字段: %s\n', strjoin(fieldnames(fusion_models), ', '));

for ii = 1:popsize
   lam = GApop(ii, 1);
    gamma = GApop(ii, 2);
    h = GApop(ii, 3);
    fit(ii) = model_selection_fitness(fusion_models, x_means, x_stds, lam, gamma, h, K1, K2, K3,model_probs);
    
    disp('==================================================');
end

fitness = fit;
initial_diversity = std(fitness);
[bestfitness, bestindex] = max(fitness);
zbest = GApop(bestindex,:);
gbest = GApop;
fitnessgbest = fitness;
fitnesszbest = bestfitness;
curve(1) = fitnesszbest;

%% 迭代寻优
for i = 1:maxgen
    gen_start = tic;
    gen_sm_time = 0;
    gen_sim_time = 0;
    
    disp(['变异次数', num2str(i-1)]);
    [GApop, gbest, fitnessgbest] = safe_pop_adjust(GApop, gbest, fitnessgbest, popsize, lenchrom, bound);
    GApop = Select2(GApop, fitness, popsize);
    [GApop, gbest, fitnessgbest] = safe_pop_adjust(GApop, gbest, fitnessgbest, popsize, lenchrom, bound);
    GApop = Cross(pc, lenchrom, GApop, popsize, bound);
    [GApop, gbest, fitnessgbest] = safe_pop_adjust(GApop, gbest, fitnessgbest, popsize, lenchrom, bound);
    GApop = Mutation(pm, lenchrom, GApop, popsize, [i maxgen], bound);
    pop = GApop;
    if size(pop, 1) ~= popsize
        [pop, gbest, fitnessgbest] = safe_pop_adjust(pop, gbest, fitnessgbest, popsize, lenchrom, bound);
    end
    
    for j = 1:popsize
        lam = GApop(j, 1);
        gamma = GApop(j, 2);
        h = GApop(j, 3);
        sm_start = tic;
        fit(j) = model_selection_fitness(fusion_models, x_means, x_stds, lam, gamma, h, K1, K2, K3,model_probs);
        gen_sm_time = gen_sm_time + toc(sm_start);
        fitness(j) = fit(j);
        
        if fitness(j) < fitnessgbest(j)
            gbest(j, :) = pop(j, :);
            fitnessgbest(j) = fitness(j);
        end
        if fitness(j) < fitnesszbest
            zbest = pop(j, :);
            fitnesszbest = fitness(j);
        end
        exploration_data_EI = [exploration_data_EI; GApop(j,1), GApop(j,2), i];
    end

    if mod(i, 10) == 0
        pop_design = pop(:, 1:3);
        acquisition_values = calculate_acquisition(pop_design, fusion_models, model_probs, x_means, x_stds, fitnesszbest, K1, K2, K3);
        num_verify = min(30, popsize);
        [~, ei_sorted_idx] = sort(acquisition_values, 'descend');
        verify_idx = ei_sorted_idx(1:num_verify);
        new_data = struct();
        ei_values = zeros(length(verify_idx), 1);

        for k = 1:length(verify_idx)
            idx = verify_idx(k);
            lam_verify = pop(idx, 1);
            gamma_verify = pop(idx, 2);
            h_verify = pop(idx, 3);

            sim_start = tic;
            [ST_real, ITAE_real, SSE_real] = run_real_simulation(lam_verify, gamma_verify, h_verify);
            gen_sim_time = gen_sim_time + toc(sim_start);

            new_data(k).lam = lam_verify;
            new_data(k).gamma = gamma_verify;
            new_data(k).h = h_verify;
            new_data(k).ST = ST_real;
            new_data(k).ITAE = ITAE_real;
            new_data(k).SSE = SSE_real;
            ei_values(k) = acquisition_values(idx);

            rec.idx = i;
            rec.lam = lam_verify;
            rec.gamma = gamma_verify;
            rec.h = h_verify;
            rec.ST_real = ST_real;
            rec.ITAE_real = ITAE_real;
            rec.SSE_real = SSE_real;
            rec.fitness_r = K1*ST_real + K2*ITAE_real + K3*SSE_real;
            rec.ei_value = ei_values(k);
            errLog(end+1) = rec;
            
            fprintf('EI选择: lam=%.6f, gamma=%.6f, h=%.6f, EI=%.4f, 真实适应度=%.4f\n', ...
        lam_verify, gamma_verify, h_verify, ei_values(k), rec.fitness_r);
            exploration_data_EI = [exploration_data_EI; pop(idx,1), pop(idx,2), i];
        end
        
        save('exploration_data_with_EI.mat', 'exploration_data_EI');
        fprintf('EI主动学习: 选择了%d个个体，平均EI=%.4f，最大EI=%.4f\n', ...
                num_verify, mean(ei_values), max(ei_values));
        
        if ~isempty(new_data)
            new_X = [[new_data.lam]', [new_data.gamma]', [new_data.h]'];
            new_Y_st = [new_data.ST]';
            new_Y_itae = [new_data.ITAE]';
            new_Y_sse = [new_data.SSE]';
            
            [new_X, new_Y_st, new_Y_itae, new_Y_sse] = remove_duplicate_data(...
    new_X, new_Y_st, new_Y_itae, new_Y_sse, X_data, Y_st, Y_itae, Y_sse);
            
            if ~isempty(new_X)
                X_data = [X_data; new_X];
                Y_st = [Y_st; new_Y_st];
                Y_itae = [Y_itae; new_Y_itae];
                Y_sse = [Y_sse; new_Y_sse];
                fprintf('添加了%d个新数据点，数据集大小: %d\n', size(new_X, 1), size(X_data, 1));
            end
            
            current_probs = fusion_models.model_selection_probs;
            [fusion_models, x_means, x_stds] = train_models(X_data, Y_st, Y_itae, Y_sse, fusion_models);
            [fusion_models, ~, ~] = evaluate_updated_models(i, X_data, Y_st, Y_itae, Y_sse, fusion_models, x_means, x_stds, Max_iter);
            % 重新获取更新后的概率
            if isfield(fusion_models, 'model_selection_probs')
                probs = fusion_models.model_selection_probs;
            else
                probs = [1/3, 1/3, 1/3];  % fallback
            end
            model_probs.st = probs;
            model_probs.itae = probs;
            model_probs.sse = probs;
            save('models/fusion_models.mat', 'fusion_models');
            save('models/data_scaling_params.mat', 'x_means', 'x_stds');
            save('updated_dataset.mat', 'X_data', 'Y_st', 'Y_itae', 'Y_sse');
            fprintf('模型更新完成 | 数据集大小: %d\n', size(X_data, 1));

            if ~isempty(ei_values) && exist('ei_history', 'var')
                try
                    ei_history.generation(end+1) = i;
                    ei_history.avg_ei(end+1) = mean(ei_values);
                    ei_history.max_ei(end+1) = max(ei_values);
                    ei_history.num_simulations(end+1) = length(verify_idx);
                catch
                    fprintf('记录EI历史时出错，跳过本次记录\n');
                end
            end
        end
    end
    
    disp(['第 ', num2str(i), ' 代最优适应度: ', num2str(fitnesszbest)]);
    curve(i) = fitnesszbest;
    gen_total_time = toc(gen_start);
    gen_other_time = gen_total_time - gen_sm_time - gen_sim_time;
    
    time_data.generation(end+1) = i;
    time_data.total_time(end+1) = gen_total_time;
    time_data.sm_time(end+1) = gen_sm_time;
    time_data.sim_time(end+1) = gen_sim_time;
    time_data.other_time(end+1) = gen_other_time;
    fprintf('[时间统计] 代: %d | 总时间: %.2fs | 代理模型: %.2fs | 仿真: %.2fs | 其他: %.2fs\n',...
            i, gen_total_time, gen_sm_time, gen_sim_time, gen_other_time);
end

Best_score = fitnesszbest;
Best_pos = zbest;
disp(['最优参数 (lam, gamma, h): ', num2str(Best_pos)]);
disp(['全局最佳适应度值: ', num2str(Best_score)]);

figure;
plot(1:maxgen, curve);
xlabel('Generation');
ylabel('Best Fitness');
title('Best Fitness vs Generation');
grid on;

lam_final = Best_pos(1);
gamma_final = Best_pos(2);
h_final = Best_pos(3);
[ST_final, ITAE_final, SSE_final] = run_real_simulation(lam_final, gamma_final, h_final);
fitness_final = K1*ST_final + K2*ITAE_final + K3*SSE_final;
fprintf('\n===== 最终结果 =====\n');
fprintf('最优参数: lam = %.8f, gamma = %.4f, h = %.4f\n', lam_final, gamma_final, h_final);
fprintf('性能指标: ST = %.4f, ITAE = %.4f, SSE = %.4f\n', ST_final, ITAE_final, SSE_final);
fprintf('适应度值: %.4f\n', fitness_final);

total_elapsed_time = toc(total_start_time);
plot_time_comparison(time_data, total_elapsed_time);
plot_selection_probabilities(selection_prob_history);
plot_model_accuracy_comparison(evaluation_history);
plot_ei_history(ei_history);
save('time_statistics.mat', 'time_data', 'total_elapsed_time');
plot_probability_changes(prob_change_history);

function fitness = model_selection_fitness(fusion_models, x_means, x_stds, lam, gamma, h, K1, K2, K3,model_probs)
    X = [lam, gamma, h];
    X_scaled = (X - x_means) ./ x_stds;
    probs = fusion_models.model_selection_probs;
    fprintf('当前模型选择概率: Kriging=%.3f, RBF=%.3f, SVR=%.3f | ', ...
            probs(1), probs(2), probs(3));    
    cum_probs = cumsum(probs);
    r = rand;
    if r <= cum_probs(1)
        selected_model = 1;
    elseif r <= cum_probs(2)
        selected_model = 2;
    else
        selected_model = 3;
    end
    [ST_pred, ITAE_pred, SSE_pred] = predict_with_selected_model(...
        fusion_models, x_means, x_stds, lam, gamma, h,model_probs);
    fitness = K1*ST_pred + K2*ITAE_pred + K3*SSE_pred;
    model_names = {'Kriging', 'RBF', 'SVR'};
    fprintf(' | 选择模型: %s (概率=%.3f) | Pred: ST=%.4f, ITAE=%.4f, SSE=%.4f | Fit=%.4f\n', ...
            model_names{selected_model}, probs(selected_model), ...
            ST_pred, ITAE_pred, SSE_pred, fitness);
    
  if fitness < 0
    fitness = 10;   % 或一个足够大的惩罚值
  end
end

function [ST_pred, ITAE_pred, SSE_pred] = predict_with_selected_model(...
        fusion_models, x_means, x_stds, lam, gamma, h,model_probs)
    % 输入标准化
    X = [lam, gamma, h];
    X_scaled = (X - x_means) ./ x_stds;
    
    % 获取各输出的模型列表
    st_models = fusion_models.st.models;   % {kriging, rbf, svr}
    itae_models = fusion_models.itae.models;
    sse_models = fusion_models.sse.models;
    
    % ----- 预测各模型的原始输出（在标准化空间）-----
    % ST
    pred_st_krig = predict(st_models{1}, X_scaled);
    pred_st_rbf  = sim(st_models{2}, X_scaled')';
    pred_st_svr  = predict(st_models{3}, X_scaled);
    % ITAE
    pred_itae_krig = predict(itae_models{1}, X_scaled);
    pred_itae_rbf  = sim(itae_models{2}, X_scaled')';
    pred_itae_svr  = predict(itae_models{3}, X_scaled);
    % SSE
    pred_sse_krig = predict(sse_models{1}, X_scaled);
    pred_sse_rbf  = sim(sse_models{2}, X_scaled')';
    pred_sse_svr  = predict(sse_models{3}, X_scaled);
    
    % ----- 使用模型选择概率加权融合 -----
    ST_pred_scaled = model_probs.st(1)*pred_st_krig + model_probs.st(2)*pred_st_rbf + model_probs.st(3)*pred_st_svr;
    ITAE_pred_scaled = model_probs.itae(1)*pred_itae_krig + model_probs.itae(2)*pred_itae_rbf + model_probs.itae(3)*pred_itae_svr;
    SSE_pred_scaled = model_probs.sse(1)*pred_sse_krig + model_probs.sse(2)*pred_sse_rbf + model_probs.sse(3)*pred_sse_svr;
    
    % 反标准化输出（恢复原始量纲）
    ST_pred = ST_pred_scaled * fusion_models.st.y_std + fusion_models.st.y_mean;
    ITAE_pred = ITAE_pred_scaled * fusion_models.itae.y_std + fusion_models.itae.y_mean;
    SSE_pred = SSE_pred_scaled * fusion_models.sse.y_std + fusion_models.sse.y_mean;
    
end
function [new_X, new_Y_st, new_Y_itae, new_Y_sse] = remove_duplicate_data(...
    new_X, new_Y_st, new_Y_itae, new_Y_sse, X_data, Y_st, Y_itae, Y_sse)
    is_duplicate = false(size(new_X, 1), 1);
    if ~isempty(X_data)
    for j = 1:size(new_X, 1)
        distances = sqrt(sum((X_data - new_X(j, :)).^2, 2));
        if any(distances < 1e-6)
            is_duplicate(j) = true;
            fprintf('发现重复数据点: lam=%.6f, gamma=%.6f, h=%.6f\n', new_X(j,1), new_X(j,2), new_X(j,3));
        end
    end
    end
    if any(is_duplicate)
        fprintf('移除 %d 个重复数据点\n', sum(is_duplicate));
        new_X = new_X(~is_duplicate, :);
        new_Y_st = new_Y_st(~is_duplicate);
        new_Y_itae = new_Y_itae(~is_duplicate);
        new_Y_sse = new_Y_sse(~is_duplicate);
    end
end

function [ST, ITAE, SSE] = run_real_simulation(lam, gamma, h)
    modelName = 'Buck_NTSMC_Base_Optimized';
    % 创建 SimulationInput 对象
    simInput = Simulink.SimulationInput(modelName);
    simInput = simInput.setBlockParameter([modelName '/lam_in'], 'Value', num2str(lam));
    simInput = simInput.setBlockParameter([modelName '/gamma_in'], 'Value', num2str(gamma));
    simInput = simInput.setBlockParameter([modelName '/h_in'], 'Value', num2str(h));
    simInput = simInput.setModelParameter('StopTime', '0.3');
    out = sim(simInput);
    
    t = out.simout.time(:, 1);
    vol = out.simout.signals.values(:, 1);
    
    % 计算性能指标（VRef=15, PCTvst=0.02, Ns=500）
    [ST, SSE, ITAE] = evaluation1(15, 0.02, 500, t, vol);
    
    fprintf('参数: lam=%.4f, gamma=%.4f, h=%.4f | ST=%.6f, ITAE=%.6f, SSE=%.6f\n', ...
            lam, gamma, h, ST, ITAE, SSE);
end

function [pop, gbest, fitnessgbest] = safe_pop_adjust(pop, gbest, fitnessgbest, popsize, lenchrom, bound)
    current_size = size(pop, 1);
    if current_size < popsize
        num_missing = popsize - current_size;
        new_inds = zeros(num_missing, lenchrom);
        for i = 1:num_missing
            new_inds(i, :) = Code(lenchrom, bound);
        end
        pop = [pop; new_inds];
        gbest = [gbest; new_inds];
        fitnessgbest = [fitnessgbest, inf(1, num_missing)];
    elseif current_size > popsize
        pop = pop(1:popsize, :);
        gbest = gbest(1:popsize, :);
        fitnessgbest = fitnessgbest(1:popsize);
    end
    for i = 1:size(pop,1)
        pop(i,:) = max(bound(1,:), min(bound(2,:), pop(i,:)));
    end
end

% function selection_probs = calculate_selection_probs(r2_values, uncertainty_values, generation, max_generations)
% 
%     epsilon = 1e-6;
%     lambda = 0.8;           % 原始得分缩放因子
%     beta = 0.5;             % 偏置强度（可调，建议 0.3~0.7）
% 
%     % 计算原始得分（基于 R²/δ）
%     avg_r2_krig = mean([r2_values.st_r2_krig, r2_values.itae_r2_krig, r2_values.sse_r2_krig]);
%     avg_r2_rbf  = mean([r2_values.st_r2_rbf,  r2_values.itae_r2_rbf,  r2_values.sse_r2_rbf]);
%     avg_r2_svr  = mean([r2_values.st_r2_svr,  r2_values.itae_r2_svr,  r2_values.sse_r2_svr]);
% 
%     avg_unc_krig = mean([uncertainty_values.st_unc_krig, uncertainty_values.itae_unc_krig, uncertainty_values.sse_unc_krig]) + epsilon;
%     avg_unc_rbf  = mean([uncertainty_values.st_unc_rbf,  uncertainty_values.itae_unc_rbf,  uncertainty_values.sse_unc_rbf]) + epsilon;
%     avg_unc_svr  = mean([uncertainty_values.st_unc_svr,  uncertainty_values.itae_unc_svr,  uncertainty_values.sse_unc_svr]) + epsilon;
% 
%     raw_scores = lambda * [avg_r2_krig/avg_unc_krig, avg_r2_rbf/avg_unc_rbf, avg_r2_svr/avg_unc_svr];
% 
%     % 随代数变化的连续偏置（无分段，完全平滑）
%     progress = generation / max_generations;   % 0 → 1
%     bias_krig = 10 * (1 - progress);
%     bias_rbf  = 10 * progress;
%     bias_svr  = 10 * sin(pi * progress);
% 
%     biases = [bias_krig, bias_rbf, bias_svr];
% 
%     % 组合得分
%     combined_scores = raw_scores + beta * biases;
% 
%     % Softmax 转换
%     combined_scores = combined_scores - max(combined_scores);
%     exp_scores = exp(combined_scores);
%     probs = exp_scores / sum(exp_scores);
% 
%     % 最低概率限制（保持探索）
%     min_prob = 0.15;
%     probs = max(probs, min_prob);
%     probs = probs / sum(probs);
% 
%     selection_probs = probs;
% 
%     % 打印信息
%     fprintf('平均R² - Kriging: %.4f, RBF: %.4f, SVR: %.4f\n', avg_r2_krig, avg_r2_rbf, avg_r2_svr);
%     fprintf('平均不确定度 - Kriging: %.4f, RBF: %.4f, SVR: %.4f\n', avg_unc_krig, avg_unc_rbf, avg_unc_svr);
%     fprintf('偏置项 - Kriging: %.4f, RBF: %.4f, SVR: %.4f\n', bias_krig, bias_rbf, bias_svr);
%     fprintf('Softmax概率: Kriging=%.4f, RBF=%.4f, SVR=%.4f\n', probs(1), probs(2), probs(3));
% end
function selection_probs = calculate_selection_probs(r2_values, uncertainty_values, generation, max_generations)
    % 按照论文公式计算模型选择概率（基于平均 R² 和平均不确定度）
    epsilon = 1e-6;
    lambda = 0.8;   % 可调参数，默认 1
    
    avg_r2_krig = mean([r2_values.st_r2_krig, r2_values.itae_r2_krig, r2_values.sse_r2_krig]);
    avg_r2_rbf  = mean([r2_values.st_r2_rbf,  r2_values.itae_r2_rbf,  r2_values.sse_r2_rbf]);
    avg_r2_svr  = mean([r2_values.st_r2_svr,  r2_values.itae_r2_svr,  r2_values.sse_r2_svr]);
    
    avg_unc_krig = mean([uncertainty_values.st_unc_krig, uncertainty_values.itae_unc_krig, uncertainty_values.sse_unc_krig]) + epsilon;
    avg_unc_rbf  = mean([uncertainty_values.st_unc_rbf,  uncertainty_values.itae_unc_rbf,  uncertainty_values.sse_unc_rbf]) + epsilon;
    avg_unc_svr  = mean([uncertainty_values.st_unc_svr,  uncertainty_values.itae_unc_svr,  uncertainty_values.sse_unc_svr]) + epsilon;
    
    % 组装向量
    avg_r2 = [avg_r2_krig, avg_r2_rbf, avg_r2_svr];
    avg_unc = [avg_unc_krig, avg_unc_rbf, avg_unc_svr];
    
    % 计算得分：lambda * (R² / δ)
    scores = lambda * (avg_r2 ./ avg_unc);
    
    % Softmax 转换（数值稳定）
    scores = scores - max(scores);
    exp_scores = exp(scores);
    probs = exp_scores / sum(exp_scores);
    min_prob = 0.15;   % 最低选择概率（可调整，例如 0.05 或 0.1）
    probs = max(probs, min_prob);
    probs = probs / sum(probs);   % 重新归一化，使和为1
    selection_probs = probs;

    % 打印信息
    fprintf('平均R² - Kriging: %.4f, RBF: %.4f, SVR: %.4f\n', avg_r2(1), avg_r2(2), avg_r2(3));
    fprintf('平均不确定度 - Kriging: %.4f, RBF: %.4f, SVR: %.4f\n', avg_unc(1), avg_unc(2), avg_unc(3));
    fprintf('Softmax概率: Kriging=%.4f, RBF=%.4f, SVR=%.4f\n', probs(1), probs(2), probs(3));

    
end
function [fusion_models, r2_values, uncertainty_values] = evaluate_updated_models(generation, X_data, Y_st, Y_itae, Y_sse, ...
                                 fusion_models, x_means, x_stds, max_generations)
    fprintf('\n===== 第 %d 代模型评估=====\n', generation);
    r2_values = struct();
    uncertainty_values = struct();
    output_names = {'st', 'itae', 'sse'};
    model_types = {'krig', 'svr', 'rbf'};
    for k = 1:3
        switch k
            case 1; Y = Y_st; output_name = output_names{1};
            case 2; Y = Y_itae; output_name = output_names{2};
            case 3; Y = Y_sse; output_name = output_names{3};
        end
        fprintf('评估 %s 模型...\n', output_name);
        for m = 1:3
            model_type = model_types{m};
            [R2, rmse, delta] = five_fold_CV(model_type, X_data, Y);
            r2_values.([output_name '_r2_' model_type]) = R2;
            uncertainty_values.([output_name '_rmse_' model_type]) = rmse;
            uncertainty_values.([output_name '_delta_' model_type]) = delta;
            fprintf('  %s: R² = %.4f, RMSE = %.4f, δ = %.4f\n', model_type, R2, rmse, delta);
        end
    end
    required_delta_fields = {
        'st_delta_krig', 'st_delta_rbf', 'st_delta_svr', ...
        'itae_delta_krig', 'itae_delta_rbf', 'itae_delta_svr', ...
        'sse_delta_krig', 'sse_delta_rbf', 'sse_delta_svr'
    };
    required_rmse_fields = {
        'st_rmse_krig', 'st_rmse_rbf', 'st_rmse_svr', ...
        'itae_rmse_krig', 'itae_rmse_rbf', 'itae_rmse_svr', ...
        'sse_rmse_krig', 'sse_rmse_rbf', 'sse_rmse_svr'
    };
    all_fields = [required_delta_fields, required_rmse_fields];
    for i = 1:length(all_fields)
        if ~isfield(uncertainty_values, all_fields{i})
            warning('字段 %s 缺失，使用默认值 1', all_fields{i});
            uncertainty_values.(all_fields{i}) = 1;
        end
    end
    uncertainty_values.st_unc_krig = uncertainty_values.st_delta_krig;
    uncertainty_values.st_unc_rbf  = uncertainty_values.st_delta_rbf;
    uncertainty_values.st_unc_svr  = uncertainty_values.st_delta_svr;
    uncertainty_values.itae_unc_krig = uncertainty_values.itae_delta_krig;
    uncertainty_values.itae_unc_rbf  = uncertainty_values.itae_delta_rbf;
    uncertainty_values.itae_unc_svr  = uncertainty_values.itae_delta_svr;
    uncertainty_values.sse_unc_krig = uncertainty_values.sse_delta_krig;
    uncertainty_values.sse_unc_rbf  = uncertainty_values.sse_delta_rbf;
    uncertainty_values.sse_unc_svr  = uncertainty_values.sse_delta_svr;
    
    current_eval = struct();
    current_eval.generation = generation;
    current_eval.st_mae_krig = uncertainty_values.st_delta_krig;
    current_eval.st_rmse_krig = uncertainty_values.st_rmse_krig;
    current_eval.st_r2_krig   = r2_values.st_r2_krig;
    current_eval.st_mae_rbf   = uncertainty_values.st_delta_rbf;
    current_eval.st_rmse_rbf  = uncertainty_values.st_rmse_rbf;
    current_eval.st_r2_rbf    = r2_values.st_r2_rbf;
    current_eval.st_mae_svr   = uncertainty_values.st_delta_svr;
    current_eval.st_rmse_svr  = uncertainty_values.st_rmse_svr;
    current_eval.st_r2_svr    = r2_values.st_r2_svr;
    
    current_eval.itae_mae_krig = uncertainty_values.itae_delta_krig;
    current_eval.itae_rmse_krig = uncertainty_values.itae_rmse_krig;
    current_eval.itae_r2_krig   = r2_values.itae_r2_krig;
    current_eval.itae_mae_rbf   = uncertainty_values.itae_delta_rbf;
    current_eval.itae_rmse_rbf  = uncertainty_values.itae_rmse_rbf;
    current_eval.itae_r2_rbf    = r2_values.itae_r2_rbf;
    current_eval.itae_mae_svr   = uncertainty_values.itae_delta_svr;
    current_eval.itae_rmse_svr  = uncertainty_values.itae_rmse_svr;
    current_eval.itae_r2_svr    = r2_values.itae_r2_svr;
    
    current_eval.sse_mae_krig = uncertainty_values.sse_delta_krig;
    current_eval.sse_rmse_krig = uncertainty_values.sse_rmse_krig;
    current_eval.sse_r2_krig   = r2_values.sse_r2_krig;
    current_eval.sse_mae_rbf   = uncertainty_values.sse_delta_rbf;
    current_eval.sse_rmse_rbf  = uncertainty_values.sse_rmse_rbf;
    current_eval.sse_r2_rbf    = r2_values.sse_r2_rbf;
    current_eval.sse_mae_svr   = uncertainty_values.sse_delta_svr;
    current_eval.sse_rmse_svr  = uncertainty_values.sse_rmse_svr;
    current_eval.sse_r2_svr    = r2_values.sse_r2_svr;
    
    global evaluation_history;
    if isempty(evaluation_history)
        evaluation_history = current_eval;
    else
        eval_fields = fieldnames(evaluation_history);
        for i = 1:length(eval_fields)
            if ~isfield(current_eval, eval_fields{i})
                current_eval.(eval_fields{i}) = NaN;
            end
        end
        evaluation_history = [evaluation_history; current_eval];
    end
    
    fprintf('\n===== 计算模型选择概率 =====\n');
     fusion_models.st.delta_krig = uncertainty_values.st_delta_krig;
    fusion_models.st.delta_rbf  = uncertainty_values.st_delta_rbf;
    fusion_models.st.delta_svr  = uncertainty_values.st_delta_svr;
    % ITAE
    fusion_models.itae.delta_krig = uncertainty_values.itae_delta_krig;
    fusion_models.itae.delta_rbf  = uncertainty_values.itae_delta_rbf;
    fusion_models.itae.delta_svr  = uncertainty_values.itae_delta_svr;
    % SSE
    fusion_models.sse.delta_krig = uncertainty_values.sse_delta_krig;
    fusion_models.sse.delta_rbf  = uncertainty_values.sse_delta_rbf;
    fusion_models.sse.delta_svr  = uncertainty_values.sse_delta_svr;
    X_scaled = (X_data - x_means) ./ x_stds;
    fusion_models.X_train_scaled = X_scaled;
    if size(X_scaled, 1) > 1
        fusion_models.d_max = max(pdist(X_scaled));
    else
        fusion_models.d_max = 1;
    end
    selection_probs = calculate_selection_probs(r2_values, uncertainty_values, generation, max_generations);
    fusion_models.model_selection_probs = selection_probs;
    fusion_models.model_selection_probs = selection_probs;
    global selection_prob_history;
    selection_prob_history.generation(end+1) = generation;
    selection_prob_history.kriging_prob(end+1) = selection_probs(1);
    selection_prob_history.rbf_prob(end+1) = selection_probs(2);
    selection_prob_history.svr_prob(end+1) = selection_probs(3);
    
    fprintf('模型选择概率更新: Kriging=%.3f, RBF=%.3f, SVR=%.3f\n', ...
            selection_probs(1), selection_probs(2), selection_probs(3));
    
    global prob_change_history;
    prob_change_history.generation(end+1) = generation;
    prob_change_history.kriging_prob(end+1) = selection_probs(1);
    prob_change_history.rbf_prob(end+1) = selection_probs(2);
    prob_change_history.svr_prob(end+1) = selection_probs(3);
    prob_change_history.st_r2_krig(end+1) = r2_values.st_r2_krig;
    prob_change_history.st_r2_rbf(end+1) = r2_values.st_r2_rbf;
    prob_change_history.st_r2_svr(end+1) = r2_values.st_r2_svr;
    prob_change_history.itae_r2_krig(end+1) = r2_values.itae_r2_krig;
    prob_change_history.itae_r2_rbf(end+1) = r2_values.itae_r2_rbf;
    prob_change_history.itae_r2_svr(end+1) = r2_values.itae_r2_svr;
    prob_change_history.sse_r2_krig(end+1) = r2_values.sse_r2_krig;
    prob_change_history.sse_r2_rbf(end+1) = r2_values.sse_r2_rbf;
    prob_change_history.sse_r2_svr(end+1) = r2_values.sse_r2_svr;
  
end

function ei = calculate_acquisition(pop, fusion_models, model_probs, x_means, x_stds, f_best, K1, K2, K3)
    
    n_points = size(pop, 1);
    ei = zeros(n_points, 1);
    
    % 提取训练集信息（用于距离自适应不确定度）
    X_train_scaled = fusion_models.X_train_scaled;   % 训练集标准化坐标
    d_max = fusion_models.d_max;                     % 训练集最大距离
    
    for i = 1:n_points
        x = pop(i, 1:3);                % 设计变量
        x_scaled = (x - x_means) ./ x_stds;
        
        % 计算当前点到训练集的最小距离
        if isempty(X_train_scaled)
            d_min = 0;
        else
            distances = vecnorm(X_train_scaled - x_scaled, 2, 2);
            d_min = min(distances);
        end
        
        % ---- 处理 ST 输出 ----
        st_models = fusion_models.st.models;
        st_probs = model_probs.st;   % [p_krig, p_rbf, p_svr]
        
        % Kriging 预测均值和方差
        [mu_st_krig, sigma2_st_krig] = predict(st_models{1}, x_scaled);
        % RBF 预测均值
        mu_st_rbf = sim(st_models{2}, x_scaled')';
        % SVR 预测均值
        mu_st_svr = predict(st_models{3}, x_scaled);
        
        % 获取 RBF 和 SVR 的不确定度 δ（从 fusion_models 中读取）
        delta_st_rbf = fusion_models.st.delta_rbf;
        delta_st_svr = fusion_models.st.delta_svr;
        % 距离自适应方差
        sigma2_st_rbf = (delta_st_rbf * (1 + d_min / d_max))^2;
        sigma2_st_svr = (delta_st_svr * (1 + d_min / d_max))^2;
        
        % ST 集成均值和方差
        mu_st = st_probs(1)*mu_st_krig + st_probs(2)*mu_st_rbf + st_probs(3)*mu_st_svr;
        sigma2_st = st_probs(1)*(sigma2_st_krig + (mu_st_krig - mu_st)^2) + ...
                    st_probs(2)*(sigma2_st_rbf + (mu_st_rbf - mu_st)^2) + ...
                    st_probs(3)*(sigma2_st_svr + (mu_st_svr - mu_st)^2);
        
        % ---- 处理 ITAE 输出 ----
        itae_models = fusion_models.itae.models;
        itae_probs = model_probs.itae;
        [mu_itae_krig, sigma2_itae_krig] = predict(itae_models{1}, x_scaled);
        mu_itae_rbf = sim(itae_models{2}, x_scaled')';
        mu_itae_svr = predict(itae_models{3}, x_scaled);
        
        delta_itae_rbf = fusion_models.itae.delta_rbf;
        delta_itae_svr = fusion_models.itae.delta_svr;
        sigma2_itae_rbf = (delta_itae_rbf * (1 + d_min / d_max))^2;
        sigma2_itae_svr = (delta_itae_svr * (1 + d_min / d_max))^2;
        
        mu_itae = itae_probs(1)*mu_itae_krig + itae_probs(2)*mu_itae_rbf + itae_probs(3)*mu_itae_svr;
        sigma2_itae = itae_probs(1)*(sigma2_itae_krig + (mu_itae_krig - mu_itae)^2) + ...
                      itae_probs(2)*(sigma2_itae_rbf + (mu_itae_rbf - mu_itae)^2) + ...
                      itae_probs(3)*(sigma2_itae_svr + (mu_itae_svr - mu_itae)^2);
        
        % ---- 处理 SSE 输出 ----
        sse_models = fusion_models.sse.models;
        sse_probs = model_probs.sse;
        [mu_sse_krig, sigma2_sse_krig] = predict(sse_models{1}, x_scaled);
        mu_sse_rbf = sim(sse_models{2}, x_scaled')';
        mu_sse_svr = predict(sse_models{3}, x_scaled);
        
        delta_sse_rbf = fusion_models.sse.delta_rbf;
        delta_sse_svr = fusion_models.sse.delta_svr;
        sigma2_sse_rbf = (delta_sse_rbf * (1 + d_min / d_max))^2;
        sigma2_sse_svr = (delta_sse_svr * (1 + d_min / d_max))^2;
        
        mu_sse = sse_probs(1)*mu_sse_krig + sse_probs(2)*mu_sse_rbf + sse_probs(3)*mu_sse_svr;
        sigma2_sse = sse_probs(1)*(sigma2_sse_krig + (mu_sse_krig - mu_sse)^2) + ...
                     sse_probs(2)*(sigma2_sse_rbf + (mu_sse_rbf - mu_sse)^2) + ...
                     sse_probs(3)*(sigma2_sse_svr + (mu_sse_svr - mu_sse)^2);
        
        % ---- 反标准化到原始尺度 ----
        mu_st = mu_st * fusion_models.st.y_std + fusion_models.st.y_mean;
        mu_itae = mu_itae * fusion_models.itae.y_std + fusion_models.itae.y_mean;
        mu_sse = mu_sse * fusion_models.sse.y_std + fusion_models.sse.y_mean;
        % 方差也需要缩放：Var(a*Y+b) = a^2 * Var(Y)
        sigma2_st = sigma2_st * fusion_models.st.y_std^2;
        sigma2_itae = sigma2_itae * fusion_models.itae.y_std^2;
        sigma2_sse = sigma2_sse * fusion_models.sse.y_std^2;
        
        % ---- 目标函数的均值和方差（线性组合）----
        mu_f = K1 * mu_st + K2 * mu_itae + K3 * mu_sse;
        sigma2_f = K1^2 * sigma2_st + K2^2 * sigma2_itae + K3^2 * sigma2_sse;
        sigma_f = sqrt(sigma2_f);
        
        % ---- 计算 EI（最小化问题）----
        if sigma_f < 1e-12
            ei(i) = 0;
        else
            z = (f_best - mu_f) / sigma_f;
            ei(i) = (f_best - mu_f) * normcdf(z) + sigma_f * normpdf(z);
        end
    end
end
function [R2, rmse, delta] = five_fold_CV(model_type, X, Y)
    if strcmp(model_type, 'krig')
        model_type = 'kriging';
    end
    n = size(X, 1);
    y_pred = zeros(n, 1);
    
    % 生成 5 折交叉验证索引（随机打乱）
    cv_indices = crossvalind('Kfold', n, 5);
    
    for fold = 1:5
        testIdx = (cv_indices == fold);
        trainIdx = ~testIdx;
        
        Xtrain = X(trainIdx, :);
        Ytrain = Y(trainIdx);
        Xtest  = X(testIdx, :);
        
        % 可选：去除训练集中的重复行（防止冗余）
        [Xtrain_unique, ia, ~] = unique(Xtrain, 'rows', 'stable');
        Ytrain_unique = Ytrain(ia);
        if size(Xtrain_unique, 1) < 3
            Xtrain_unique = Xtrain;
            Ytrain_unique = Ytrain;
        end
        Xtrain = Xtrain_unique;
        Ytrain = Ytrain_unique;
        
        % 标准化（基于当前折的训练集）
        x_mean = mean(Xtrain, 1);
        x_std = std(Xtrain, 0, 1);
        x_std(x_std == 0) = 1;
        y_mean = mean(Ytrain);
        y_std = std(Ytrain);
        if y_std == 0
            y_std = 1;
        end
        
        Xtrain_norm = (Xtrain - x_mean) ./ x_std;
        Xtest_norm  = (Xtest  - x_mean) ./ x_std;
        Ytrain_norm = (Ytrain - y_mean) / y_std;
        
        % 根据模型类型训练并预测
        switch model_type
            case 'kriging'
                try
                    model = dacefit(Xtrain_norm, Ytrain_norm, @regpoly0, @corrgauss, ...
                                    ones(1, size(X,2)), 1e-3*ones(1,size(X,2)), 10*ones(1,size(X,2)));
                    y_pred_norm = predictor(Xtest_norm, model);
                catch
                    y_pred_norm = zeros(size(Xtest,1), 1);
                end
            case 'svr'
                try
                    model = fitrsvm(Xtrain_norm, Ytrain_norm);
                    y_pred_norm = predict(model, Xtest_norm);
                catch
                    y_pred_norm = zeros(size(Xtest,1), 1);
                end
            case 'rbf'
                try
                    goal = 0.01;
                    spread = 1.0;
                    max_neurons = min(50, size(Xtrain, 1) - 1);
                    if max_neurons < 1, error('样本不足'); end
                    if spread <= 0, spread = 1; end
                    if goal <= 0, goal = 0.01; end
                    model = newrb(Xtrain_norm', Ytrain_norm', goal, spread, max_neurons, 0);
                    y_pred_norm = sim(model, Xtest_norm')';
                catch
                    y_pred_norm = zeros(size(Xtest,1), 1);
                end
            otherwise
                error('未知模型类型: %s', model_type);
        end
        
        % 反标准化
        y_pred(testIdx) = y_pred_norm * y_std + y_mean;
    end
    
    % 计算整体性能指标
    R2 = 1 - sum((Y - y_pred).^2) / sum((Y - mean(Y)).^2);
    rmse = sqrt(mean((Y - y_pred).^2));
    delta = mean(abs(Y - y_pred));
end

%% 选择函数
function newpop = Select2(pop, fitness, sizepop)
    maxFit = max(fitness);
    minFit = min(fitness);
    if maxFit == minFit
        % 所有适应度相等时均匀选择
        newpop = pop(randperm(size(pop,1)), :);
        newpop = newpop(1:sizepop, :);
        return;
    end
    % 线性缩放，防止负值
    fitness_transformed = (maxFit - fitness) + 0.1 * (maxFit - minFit);
    totalFit = sum(fitness_transformed);
    if totalFit == 0
        newpop = pop(randperm(size(pop,1)), :);
        newpop = newpop(1:sizepop, :);
        return;
    end
    prob = fitness_transformed / totalFit;
    cumProb = cumsum(prob);
    cumProb(end) = 1; % 确保最后一个为1
    newpop = zeros(sizepop, size(pop,2));
    for i = 1:sizepop
        r = rand;
        idx = find(cumProb >= r, 1);
        if isempty(idx)
            idx = randi(size(pop,1));
        end
        newpop(i, :) = pop(idx, :);
    end
end

%% 变异函数
function ret = Mutation(pmutation, lenchrom, chrom, sizepop, pop, bound)
    for i = 1:sizepop
        % 随机选择一个染色体进行变异
        pick = rand;
        while pick == 0, pick = rand; end
        index = ceil(pick * sizepop);
        % 变异概率决定是否变异
        pick = rand;
        if pick > pmutation
            continue;
        end
        % 变异位置
        pick = rand;
        while pick == 0, pick = rand; end
        pos = ceil(pick * sum(lenchrom));
        pos = max(1, min(pos, size(bound,1)));
        v = chrom(i, pos);
        v1 = v - bound(pos,1);
        v2 = bound(pos,2) - v;
        pick = rand;
        if pick > 0.5
            delta = v2 * (1 - pick^((1 - pop(1)/pop(2))^2));
            chrom(i, pos) = v + delta;
        else
            delta = v1 * (1 - pick^((1 - pop(1)/pop(2))^2));
            chrom(i, pos) = v - delta;
        end
        % 直接裁剪到边界内（替代原来的 while flag==0 循环）
        chrom(i, pos) = max(bound(pos,1), min(bound(pos,2), chrom(i, pos)));
    end
    ret = chrom;
end

%% 交叉函数 
function chrom = Cross(pcross, lenchrom, chrom, sizepop, bound)
    % 确保种群大小为偶数
    if mod(sizepop, 2) ~= 0
        chrom = [chrom; chrom(end, :)];
        sizepop = size(chrom, 1);
    end
    chrom = chrom(randperm(sizepop), :);
    newchrom = chrom;
    for i = 1:2:sizepop
        if rand > pcross
            continue;
        end
        parent1 = chrom(i, :);
        parent2 = chrom(i+1, :);
        pos = randi(lenchrom);
        alpha = rand;
        child1 = parent1;
        child2 = parent2;
        child1(pos) = alpha * parent2(pos) + (1 - alpha) * parent1(pos);
        child2(pos) = alpha * parent1(pos) + (1 - alpha) * parent2(pos);
        % 裁剪到边界内
        child1 = max(bound(1,:), min(bound(2,:), child1));
        child2 = max(bound(1,:), min(bound(2,:), child2));
        newchrom(i, :) = child1;
        newchrom(i+1, :) = child2;
    end
    if size(newchrom, 1) > sizepop
        newchrom = newchrom(1:sizepop, :);
    end
    chrom = newchrom;
end

%% 判断是否在范围内
function flag=test(lenchrom,bound,code)
% 检查输入参数的维度是否匹配
[n, m] = size(bound);
[codeLength, ~] = size(code);
if codeLength > n
    error('The length of code exceeds the number of bounds provided.');
end

tol = 1e-10;   % 允许的误差
    flag = 1;
    for i = 1:lenchrom
        if code(i) < bound(i,1) - tol || code(i) > bound(i,2) + tol
            flag = 0;
            return;
        end
    end
end

%% 编码函数
function ret=Code(lenchrom,bound)

    max_attempts = 1000;  % 最大尝试次数，防止无限循环
    attempt = 0;
    
    while attempt < max_attempts
        attempt = attempt + 1;
        
        % 方法1: 直接随机生成（更高效）
        ret = zeros(1, lenchrom);
        for j = 1:lenchrom
            ret(j) = bound(1, j) + (bound(2, j) - bound(1, j)) * rand;
        end
        
        % 方法2: 使用向量化生成（更简洁）
        % ret = bound(1, :) + (bound(2, :) - bound(1, :)) .* rand(1, lenchrom);
        
        % 直接边界检查（避免调用test函数可能的问题）
        if all(ret >= bound(1, :) - 1e-10) && all(ret <= bound(2, :) + 1e-10)
            return;  % 生成成功，直接返回
        end
    end
    
    % 如果达到最大尝试次数，使用边界中点作为默认值
    warning('达到最大尝试次数，使用边界中点');
    ret = (bound(1, :) + bound(2, :)) / 2;

end

function plot_time_comparison(time_data, total_time)
    % 计算累积时间
    cum_total = cumsum(time_data.total_time);
    cum_sm = cumsum(time_data.sm_time);
    cum_sim = cumsum(time_data.sim_time);
    cum_other = cumsum(time_data.other_time);
    
    % 创建新图表
    figure('Position', [100, 100, 1200, 800]);
    
    % 1. 每代时间分解图
    subplot(2, 2, 1);
    bar([time_data.sm_time; time_data.sim_time; time_data.other_time]', 'stacked');
    legend( '代理模型','真实仿真', '训练模型', 'Location', 'northwest');
    title('每代时间分解');
    xlabel('代数');
    ylabel('时间 (秒)');
    grid on;
    
    % 2. 累积时间对比图
    subplot(2, 2, 2);
    plot(time_data.generation, cum_total, 'k-', 'LineWidth', 2); hold on;
    plot(time_data.generation, cum_sm, 'b--', 'LineWidth', 1.5);
    plot(time_data.generation, cum_sim, 'r--', 'LineWidth', 1.5);
    plot(time_data.generation, cum_other, 'g--', 'LineWidth', 1.5);
    hold off;
    
    legend('总时间', '代理模型', '真实仿真', '训练模型', 'Location', 'northwest');
    title('累积时间对比');
    xlabel('代数');
    ylabel('累积时间 (秒)');
    grid on;
    
    % 3. 时间占比饼图
    subplot(2, 2, 3);
    labels = {'代理模型', '真实仿真', '训练模型'};
    values = [sum(time_data.sm_time), sum(time_data.sim_time), sum(time_data.other_time)];
    explode = [0, 0.1, 0];  % 突出显示仿真部分
    pie(values, explode, labels);
    title('时间占比分布');
    
    % 4. 总时间信息
    subplot(2, 2, 4);
    axis off;
    text(0.1, 0.8, sprintf('总优化时间: %.2f 秒', total_time), 'FontSize', 12);
    text(0.1, 0.6, sprintf('= %.2f 分钟', total_time/60), 'FontSize', 12);
    text(0.1, 0.4, sprintf('代理模型总时间: %.2f 秒 (%.1f%%)', ...
        sum(time_data.sm_time), sum(time_data.sm_time)/total_time*100), 'FontSize', 12);
    text(0.1, 0.2, sprintf('真实仿真总时间: %.2f 秒 (%.1f%%)', ...
        sum(time_data.sim_time), sum(time_data.sim_time)/total_time*100), 'FontSize', 12);
    text(0.1, 0.0, sprintf('训练模型总时间: %.2f 秒 (%.1f%%)', ...
        sum(time_data.other_time), sum(time_data.other_time)/total_time*100), 'FontSize', 12);
    
    % 保存图表
    saveas(gcf, 'time_comparison.png');
    saveas(gcf, 'time_comparison.fig');
end   

function plot_selection_probabilities(selection_prob_history)
    % 创建新图形
    figure('Position', [100, 100, 1200, 600]);
    
    % 确保我们有足够的数据点
    if length(selection_prob_history.generation) < 2
        fprintf('选择概率历史数据不足，无法绘制图表\n');
        return;
    end
    
    % 应用移动平均平滑处理
    window_size = 3; % 移动平均窗口大小
    smooth_kriging = movmean(selection_prob_history.kriging_prob * 100, window_size);
    smooth_rbf = movmean(selection_prob_history.rbf_prob * 100, window_size);
    smooth_svr = movmean(selection_prob_history.svr_prob * 100, window_size);
    
    % 绘制三条平滑后的概率曲线
    plot(selection_prob_history.generation, smooth_kriging, ...
         'b-', 'LineWidth', 2.5, 'DisplayName', 'Kriging');
    hold on;
    plot(selection_prob_history.generation, smooth_rbf, ...
         'r-', 'LineWidth', 2.5, 'DisplayName', 'RBF');
    plot(selection_prob_history.generation, smooth_svr, ...
         'g-', 'LineWidth', 2.5, 'DisplayName', 'SVR');
   

    % 设置图表属性
    xlabel('Generation', 'FontSize', 14, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
    ylabel('Selection probability (%)', 'FontSize', 14, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
    % title('代理模型选择概率随优化迭代变化', 'FontSize', 16, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
    legend('Location', 'best', 'FontSize', 12, 'FontName', 'Times New Roman');
    grid on;
    set(gca, 'FontSize', 12, 'FontName', 'Times New Roman');
    
    % 设置Y轴范围为0-100%
    ylim([0, 100]);
    
    hold off;
    
    % 保存图表
    saveas(gcf, 'model_selection_probabilities.png');
    saveas(gcf, 'model_selection_probabilities.fig');
    
    fprintf('模型选择概率图已更新并保存（平滑处理）\n');
end

function plot_model_accuracy_comparison(evaluation_history)
    % 提取代数信息
    generations = [evaluation_history.generation];
    % 根据你的 evaluation_history 字段名修改（例如 st_mae_krig, itae_mae_krig, sse_mae_krig）
    kriging_mae = ([evaluation_history.st_mae_krig] + [evaluation_history.itae_mae_krig] + [evaluation_history.sse_mae_krig]) / 3;
    rbf_mae     = ([evaluation_history.st_mae_rbf]  + [evaluation_history.itae_mae_rbf]  + [evaluation_history.sse_mae_rbf]) / 3;
    svr_mae     = ([evaluation_history.st_mae_svr]  + [evaluation_history.itae_mae_svr]  + [evaluation_history.sse_mae_svr]) / 3;
    
    figure('Name', 'Model MAE Comparison', 'Position', [100, 100, 800, 500]);
    plot(generations, kriging_mae, 'b-', 'LineWidth', 2, 'DisplayName', 'Kriging'); hold on;
    plot(generations, rbf_mae,     'r-', 'LineWidth', 2, 'DisplayName', 'RBF');
    plot(generations, svr_mae,     'g-', 'LineWidth', 2, 'DisplayName', 'SVR');
    
    xlabel('Generation', 'FontName', 'Times New Roman', 'FontSize', 12);
    ylabel('Mean Absolute Error (MAE)', 'FontName', 'Times New Roman', 'FontSize', 12);
    title('Model Accuracy Comparison (MAE)', 'FontName', 'Times New Roman', 'FontSize', 14);
    legend('Location', 'best', 'FontName', 'Times New Roman', 'FontSize', 10);
    grid on;
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 11);
    hold off;
    saveas(gcf, 'model_mae_comparison.png');
    saveas(gcf, 'model_mae_comparison.fig');
    
    fprintf('模型精度对比图已保存\n');
    
end

function plot_probability_changes(prob_change_history)
    % 绘制概率变化图表
    figure('Position', [100, 100, 1400, 1000]);
    
    % 子图1：模型选择概率变化
    subplot(2,2,1);
    plot(prob_change_history.generation, prob_change_history.kriging_prob*100, 'b-', 'LineWidth', 2);
    hold on;
    plot(prob_change_history.generation, prob_change_history.rbf_prob*100, 'r-', 'LineWidth', 2);
    plot(prob_change_history.generation, prob_change_history.svr_prob*100, 'g-', 'LineWidth', 2);
    xlabel('代数');
    ylabel('选择概率 (%)');
    title('模型选择概率变化');
    legend('Kriging', 'RBF', 'SVR', 'Location', 'best');
    grid on;
    ylim([0, 100]);
    
    % 子图2：ST模型的R²变化
    subplot(2,2,2);
    plot(prob_change_history.generation, prob_change_history.st_r2_krig*100, 'b-', 'LineWidth', 2);
    hold on;
    plot(prob_change_history.generation, prob_change_history.st_r2_rbf*100, 'r-', 'LineWidth', 2);
    plot(prob_change_history.generation, prob_change_history.st_r2_svr*100, 'g-', 'LineWidth', 2);
    xlabel('代数');
    ylabel('R² (%)');
    title('ST模型精度变化');
    legend('Kriging', 'RBF', 'SVR', 'Location', 'best');
    grid on;
    ylim([0, 100]);

    % 子图3：ITAE模型的R²变化
    subplot(2,2,3);
    plot(prob_change_history.generation, prob_change_history.itae_r2_krig*100, 'b-', 'LineWidth', 2);
    hold on;
    plot(prob_change_history.generation, prob_change_history.itae_r2_rbf*100, 'r-', 'LineWidth', 2);
    plot(prob_change_history.generation, prob_change_history.itae_r2_svr*100, 'g-', 'LineWidth', 2);
    xlabel('代数');
    ylabel('R² (%)');
    title('ITAE模型精度变化');
    legend('Kriging', 'RBF', 'SVR', 'Location', 'best');
    grid on;
    ylim([0, 100]);

    % 子图4：SSE模型的R²变化
    subplot(2,2,4);
    plot(prob_change_history.generation, prob_change_history.sse_r2_krig*100, 'b-', 'LineWidth', 2);
    hold on;
    plot(prob_change_history.generation, prob_change_history.sse_r2_rbf*100, 'r-', 'LineWidth', 2);
    plot(prob_change_history.generation, prob_change_history.sse_r2_svr*100, 'g-', 'LineWidth', 2);
    xlabel('代数');
    ylabel('R² (%)');
    title('SSE模型精度变化');
    legend('Kriging', 'RBF', 'SVR', 'Location', 'best');
    grid on;
    ylim([0, 100]);
    
    saveas(gcf, 'probability_changes.png');
    saveas(gcf, 'probability_changes.fig');
end

function plot_ei_history(ei_history)

    % 绘制EI历史图表
    figure('Position', [100, 100, 1000, 600]);
    
    subplot(2,1,1);
    plot(ei_history.generation, ei_history.avg_ei, 'b-', 'LineWidth', 2); hold on;
    plot(ei_history.generation, ei_history.max_ei, 'r-', 'LineWidth', 2);
    xlabel('代数');
    ylabel('期望改进(EI)');
    title('期望改进(EI)随优化的变化');
    legend('平均EI', '最大EI', 'Location', 'best');
    grid on;
    
    subplot(2,1,2);
    bar(ei_history.generation, ei_history.num_simulations, 'FaceColor', [0.5 0.5 0.5]);
    xlabel('代数');
    ylabel('仿真数量');
    title('每代真实仿真数量（基于EI选择）');
    grid on;
    
    saveas(gcf, 'ei_history.png');
    saveas(gcf, 'ei_history.fig');
end

