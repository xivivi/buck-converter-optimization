%% 从 LHS_400_results.mat 加载数据，训练融合代理模型
clear; clc;
clear X_test Y_st_pred;
% ========== 1. 加载数据 ==========
load('LHS_400_results.mat', 'results');   % 加载表格 results
fprintf('原始数据样本数: %d\n', height(results));

% 提取输入特征 (lam, gamma, h) 和输出 (ST, tr, SSE)
X = [results.lam, results.gamma, results.h];
Y_st = results.ST;
Y_itae = results.ITAE;
Y_sse = results.SSE;
% 5 折交叉验证
k_folds = 3;

% 确保数据一致
assert(size(X,1) == length(Y_st), 'X 和 Y_st 行数不匹配');
fprintf('总样本数: %d\n', size(X,1));

% 生成 K 折索引（确保可重复）
rng(42);  % 固定随机种子
cv_indices = crossvalind('Kfold', size(X,1), k_folds);

% 检查每个折的样本数
for f = 1:k_folds
    fprintf('Fold %d: %d 个测试样本\n', f, sum(cv_indices == f));
end

metrics_st = []; metrics_itae = []; metrics_sse = [];

for fold = 1:k_folds
    test_idx = (cv_indices == fold);
    train_idx = ~test_idx;
    
    X_train = X(train_idx, :);
    Y_st_train = Y_st(train_idx);
    Y_itae_train = Y_itae(train_idx);
    Y_sse_train = Y_sse(train_idx);
    
    X_test = X(test_idx, :);
    Y_st_test = Y_st(test_idx);
    Y_itae_test = Y_itae(test_idx);
    Y_sse_test = Y_sse(test_idx);
    
    % 打印尺寸检查
    fprintf('Fold %d: train size=%d, test size=%d\n', fold, size(X_train,1), size(X_test,1));
    
    % 训练模型
    fusion_models = train_models(X_train, Y_st_train, Y_itae_train, Y_sse_train);
    
    % 预测
    Y_st_pred = predict_fusion(fusion_models, X_test, 'st');
    Y_itae_pred = predict_fusion(fusion_models, X_test, 'tr');
    Y_sse_pred = predict_fusion(fusion_models, X_test, 'sse');
    
    % 再次检查预测长度
    if length(Y_st_test) ~= length(Y_st_pred)
        error('Fold %d: 测试集长度 %d 与预测长度 %d 不匹配', fold, length(Y_st_test), length(Y_st_pred));
    end
    
    % 计算指标
    metrics_st = [metrics_st; compute_metrics(Y_st_test, Y_st_pred)];
    metrics_itae = [metrics_itae; compute_metrics(Y_itae_test, Y_itae_pred)];
    metrics_sse = [metrics_sse; compute_metrics(Y_sse_test, Y_sse_pred)];
end
fprintf('Y_st size: %s\n', mat2str(size(Y_st)));
fprintf('Y_st_pred size: %s\n', mat2str(size(Y_st_pred)));
% 输出平均结果
fprintf('\n========== 5 折交叉验证结果 ==========\n');
print_avg_metrics('ST', metrics_st);
print_avg_metrics('TR', metrics_itae);
print_avg_metrics('SSE', metrics_sse);

function print_avg_metrics(name, metrics)
    fprintf('%s - MAE: %.6f ± %.6f, RMSE: %.6f ± %.6f, R²: %.6f ± %.6f\n', ...
        name, mean([metrics.MAE]), std([metrics.MAE]), ...
        mean([metrics.RMSE]), std([metrics.RMSE]), ...
        mean([metrics.R2]), std([metrics.R2]));
end

% ========== 5. 保存模型 ==========
save('fusion_models.mat', 'fusion_models');
save('data_scaling_params.mat', 'x_means', 'x_stds');
fprintf('\n模型已保存至 fusion_models.mat 和 data_scaling_params.mat\n');
fprintf('\n========== 训练集性能指标 ==========\n');
fprintf('ST  - MAE: %.6f, RMSE: %.6f, R²: %.6f\n', res_st.MAE, res_st.RMSE, res_st.R2);
fprintf('ITAE  - MAE: %.6f, RMSE: %.6f, R²: %.6f\n', res_tr.MAE, res_tr.RMSE, res_tr.R2);
fprintf('SSE - MAE: %.6f, RMSE: %.6f, R²: %.6f\n', res_sse.MAE, res_sse.RMSE, res_sse.R2);



function Y_pred = predict_fusion(fusion_models, X_new, output_name, weights)
    fprintf('predict_fusion: 输入 X_new 的行数 = %d\n', size(X_new, 1));
    if nargin < 4
        weights = [];
    end
    
    switch output_name
        case 'st'
            out = fusion_models.st;
        case 'tr'
            out = fusion_models.tr;
        case 'sse'
            out = fusion_models.sse;
        otherwise
            error('未知输出: %s', output_name);
    end
    
    % 标准化输入
    X_norm = (X_new - out.x_means) ./ out.x_stds;
    N = size(X_norm, 1);
    pred_norm = zeros(N, 3);
    
    % ---- Kriging 预测 ----
    krig_model = out.models{1};
    % 检查是否为有效的 DACE 模型（需要包含 C, D, beta 等字段）
    if isstruct(krig_model) && all(isfield(krig_model, {'C', 'D', 'beta'}))
        try
            for i = 1:N
                pred_norm(i,1) = predictor(X_norm(i,:), krig_model);
            end
        catch ME
            warning('load_initaldata:kriging_pred_failure', 'Kriging 预测失败: %s，使用 0', ME.message);
            pred_norm(:,1) = 0;
        end
    else
        % 虚拟模型，直接输出 0（标准化尺度）
        pred_norm(:,1) = 0;
    end
    
    % ---- RBF 预测 ----
    rbf_model = out.models{2};
    if isstruct(rbf_model) && isfield(rbf_model, 'UserData') && isempty(rbf_model.UserData.Xtrain)
        % 虚拟 RBF
        pred_norm(:,2) = 0;
    else
        try
            pred_norm(:,2) = sim(rbf_model, X_norm')';
        catch ME
            warning('load_initaldata:prediction_failure', 'RBF 预测失败: %s，使用 0', ME.message);
            pred_norm(:,2) = 0;
        end
    end
    
    % ---- SVR 预测 ----
    svr_model = out.models{3};
    if isstruct(svr_model) && isfield(svr_model, 'model') && isa(svr_model.model, 'LinearRegression')
        % 虚拟 SVR（线性回归模型）
        try
            pred_norm(:,3) = predict(svr_model.model, X_norm);
        catch
            pred_norm(:,3) = 0;
        end
    elseif isa(svr_model, 'RegressionSVM')
        try
            pred_norm(:,3) = predict(svr_model, X_norm);
        catch ME
            warning('load_initaldata:prediction_failure', 'SVR 预测失败: %s，使用 0', ME.message);
            pred_norm(:,3) = 0;
        end
    else
        pred_norm(:,3) = 0;
    end
    
    % 融合权重
    if isempty(weights)
        w = out.weights;
    else
        w = weights;
    end
    Y_pred_norm = pred_norm * w(:);
    
    % 反标准化
    Y_pred = Y_pred_norm * out.y_std + out.y_mean;
end

function m = compute_metrics(y_true, y_pred)
    y_true = y_true(:);
    y_pred = y_pred(:);
    if length(y_true) ~= length(y_pred)
        error('维度不匹配: y_true 长度 %d, y_pred 长度 %d', length(y_true), length(y_pred));
    end
    m.MAE = mean(abs(y_true - y_pred));
    m.RMSE = sqrt(mean((y_true - y_pred).^2));
    m.R2 = 1 - sum((y_true - y_pred).^2) / sum((y_true - mean(y_true)).^2);
end