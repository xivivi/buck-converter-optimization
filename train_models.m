function [fusion_models, x_means, x_stds] = train_models(X, Y_st, Y_itae, Y_sse, current_fusion_models)
    % 数据预处理和去重
    fprintf('原始数据集大小: %d\n', size(X, 1));
    
    % 去除重复的设计点
    [X_unique, unique_idx, ~] = unique(X, 'rows', 'stable');
    Y_st_unique   = Y_st(unique_idx);
    Y_itae_unique = Y_itae(unique_idx);
    Y_sse_unique  = Y_sse(unique_idx);
    
    fprintf('去重后数据集大小: %d (移除了 %d 个重复点)\n', ...
            size(X_unique, 1), size(X, 1) - size(X_unique, 1));
    
    % 检查数据量是否足够
    if size(X_unique, 1) < 10
        warning('数据点过少，可能影响模型训练质量。当前数据点: %d', size(X_unique, 1));
    end
    
    % 仅对输入进行标准化（输出保持原始尺度）
    [X_scaled, x_means, x_stds] = standardize_data(X_unique);
    
    % 训练ST模型（原始输出）
    fprintf('训练ST模型...\n');
    st_models = train_single_model(X_scaled, Y_st_unique, 'ST');
    
    % 训练ITAE模型
    fprintf('训练ITAE模型...\n');
    itae_models = train_single_model(X_scaled, Y_itae_unique, 'ITAE');
    
    % 训练SSE模型
    fprintf('训练SSE模型...\n');
    sse_models = train_single_model(X_scaled, Y_sse_unique, 'SSE');
    
    % 保留现有的选择概率（如果提供了）
    if nargin > 4 && isfield(current_fusion_models, 'model_selection_probs')
        current_probs = current_fusion_models.model_selection_probs;
        fprintf('保留现有的模型选择概率: Kriging=%.3f, RBF=%.3f, SVR=%.3f\n', ...
                current_probs(1), current_probs(2), current_probs(3));
    else
        current_probs = [1/3, 1/3, 1/3];
        fprintf('使用默认模型选择概率: [1/3, 1/3, 1/3]\n');
    end
  
    % 构建融合模型结构体（输出未标准化，因此 y_mean=0, y_std=1）
    fusion_models = struct(...
        'st', struct(...
            'models', {st_models}, ...
            'weights', [1/3, 1/3, 1/3], ...
            'y_mean', 0, ...
            'y_std', 1, ...
            'x_means', x_means, ...
            'x_stds', x_stds, ...
            'y_min', min(Y_st_unique), ...
            'y_max', max(Y_st_unique)), ...
        'itae', struct(...
            'models', {itae_models}, ...
            'weights', [1/3, 1/3, 1/3], ...
            'y_mean', 0, ...
            'y_std', 1, ...
            'x_means', x_means, ...
            'x_stds', x_stds, ...
            'y_min', min(Y_itae_unique), ...
            'y_max', max(Y_itae_unique)), ...
        'sse', struct(...
            'models', {sse_models}, ...
            'weights', [1/3, 1/3, 1/3], ...
            'y_mean', 0, ...
            'y_std', 1, ...
            'x_means', x_means, ...
            'x_stds', x_stds, ...
            'y_min', min(Y_sse_unique), ...
            'y_max', max(Y_sse_unique)), ...
        'model_selection_probs', current_probs ...
    );
   
    fprintf('模型训练完成！\n');
end

function model = train_single_model(X, Y, output_name)
    % 额外的去重检查
    [X_unique, unique_idx] = unique(X, 'rows', 'stable');
    Y_unique = Y(unique_idx);
    
    if size(X_unique, 1) < size(X, 1)
        fprintf('  - %s模型: 移除了 %d 个重复设计点\n', ...
                output_name, size(X, 1) - size(X_unique, 1));
    end
    
    if size(X_unique, 1) < 5
        error('%s模型: 数据点过少 (%d)，无法训练模型', output_name, size(X_unique, 1));
    end

    % 根据输出类型配置模型参数（与 model_initial_data.m 保持一致）
    switch output_name
        case 'ST'
            % ---------- Kriging ----------
            fprintf('  - 训练Kriging模型 (ST, fitrgp)...\n');
            try
                kriging = fitrgp(X_unique, Y_unique, ...
                    'KernelFunction', 'ardsquaredexponential', ...
                    'OptimizeHyperparameters', 'auto', ...
                    'HyperparameterOptimizationOptions', struct(...
                        'ShowPlots', false, 'Repartition', true, ...
                        'Verbose', 0, 'UseParallel', true));
            catch ME
                fprintf('  - Kriging训练失败: %s\n', ME.message);
                kriging = create_dummy_kriging();
            end
            
            % ---------- RBF ----------
            fprintf('  - 训练RBF神经网络 (ST)...\n');
            try
                goal = 1e-6;
                spread = 0.5;
                max_neurons = min(300, size(X_unique,1)-1);
                rbf = newrb(X_unique', Y_unique', goal, spread, max_neurons);
            catch ME
                fprintf('  - RBF训练失败: %s\n', ME.message);
                rbf = create_dummy_rbf();
            end
            
            % ---------- SVR ----------
            fprintf('  - 训练SVR模型 (ST)...\n');
            try
                svr = fitrsvm(X_unique, Y_unique, ...
                    'KernelFunction', 'gaussian', ...
                    'KernelScale', 'auto', ...
                    'Epsilon', 0.0003, ...
                    'BoxConstraint', 10);
            catch ME
                fprintf('  - SVR训练失败: %s\n', ME.message);
                svr = create_dummy_svr();
            end

        case 'ITAE'
            % ---------- Kriging ----------
            fprintf('  - 训练Kriging模型 (ITAE, fitrgp)...\n');
            try
                kriging = fitrgp(X_unique, Y_unique, ...
                    'KernelFunction', 'ardsquaredexponential', ...
                    'OptimizeHyperparameters', 'auto', ...
                    'HyperparameterOptimizationOptions', struct(...
                        'ShowPlots', false, 'Repartition', true, ...
                        'Verbose', 0, 'UseParallel', true));
            catch ME
                fprintf('  - Kriging训练失败: %s\n', ME.message);
                kriging = create_dummy_kriging();
            end
            
            % ---------- RBF ----------
            fprintf('  - 训练RBF神经网络 (ITAE)...\n');
            try
                goal = 1e-6;
                spread = 0.4;
                max_neurons = min(300, size(X_unique,1)-1);
                rbf = newrb(X_unique', Y_unique', goal, spread, max_neurons);
            catch ME
                fprintf('  - RBF训练失败: %s\n', ME.message);
                rbf = create_dummy_rbf();
            end
            
            % ---------- SVR ----------
            fprintf('  - 训练SVR模型 (ITAE)...\n');
            try
                svr = fitrsvm(X_unique, Y_unique, ...
                    'KernelFunction', 'gaussian', ...
                    'KernelScale', 'auto', ...
                    'Epsilon', 0.0002, ...
                    'BoxConstraint', 10, ...
                    'Standardize', true);
            catch ME
                fprintf('  - SVR训练失败: %s\n', ME.message);
                svr = create_dummy_svr();
            end
            
        case 'SSE'
            % ---------- Kriging (使用 Matern52 核，更适应粗糙响应) ----------
            fprintf('  - 训练Kriging模型 (SSE, fitrgp with matern52)...\n');
            try
                kriging = fitrgp(X_unique, Y_unique, ...
                    'KernelFunction', 'matern52', ...
                    'OptimizeHyperparameters', 'auto', ...
                    'HyperparameterOptimizationOptions', struct(...
                        'ShowPlots', false, 'Repartition', true, ...
                        'Verbose', 0, 'UseParallel', true));
            catch ME
                fprintf('  - Kriging训练失败: %s\n', ME.message);
                kriging = create_dummy_kriging();
            end
            
            % ---------- RBF ----------
            fprintf('  - 训练RBF神经网络 (SSE)...\n');
            try
                goal = 1e-5;
                spread = 0.6;
                max_neurons = min(300, size(X_unique,1)-1);
                rbf = newrb(X_unique', Y_unique', goal, spread, max_neurons);
            catch ME
                fprintf('  - RBF训练失败: %s\n', ME.message);
                rbf = create_dummy_rbf();
            end
            
            % ---------- SVR ----------
            fprintf('  - 训练SVR模型 (SSE)...\n');
            try
                svr = fitrsvm(X_unique, Y_unique, ...
                    'KernelFunction', 'gaussian', ...
                    'KernelScale', 'auto', ...
                    'Epsilon', 0.0005, ...
                    'BoxConstraint', 20, ...
                    'Standardize', true);
            catch ME
                fprintf('  - SVR训练失败: %s\n', ME.message);
                svr = create_dummy_svr();
            end
    end
    
    model = {kriging, rbf, svr};
end

function [X_norm, x_mean, x_std] = standardize_data(X)
    x_mean = mean(X, 1);
    x_std = std(X, 0, 1);
    min_std = 1e-5 * max(x_std);
    x_std(x_std < min_std) = min_std;
    X_norm = (X - x_mean) ./ x_std;
    if any(x_std < min_std)
        warning('极低方差特征被缩放: %s', mat2str(find(x_std < min_std)));
    end
end

function kriging = create_dummy_kriging()
    % 创建占位 Kriging 结构（实际预测时返回均值）
    kriging = struct('beta', 0, 'gamma', 0, 'sigma2', 1);
end

function rbf = create_dummy_rbf()
    % 占位 RBF
    rbf = struct('IW', 0, 'LW', 0, 'b', 0);
end

function svr = create_dummy_svr()
    % 占位 SVR
    svr = struct('Beta', 0, 'Bias', 0);
end