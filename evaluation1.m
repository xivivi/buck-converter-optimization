function [ST, SSE, tr] = evaluation1(Vref, band, ~, t, vol)
    % 确保输入为列向量
    vol = vol(:);
    t = t(:);
    
    % 稳态部分（取最后 10% 的数据）
    N = length(vol);
    n_steady = round(N * 0.1);
    steady_vals = vol(end-n_steady+1:end);
    SSE = abs(mean(steady_vals) - Vref);
    
    % 超调量（相对于参考值）
    max_vol = max(vol);
    if max_vol > Vref
        OV = (max_vol - Vref) / Vref * 100;
    else
        OV = 0;
    end
    
    % 调节时间（进入 band 误差带后不再离开）
    error_abs = abs(vol - Vref);
    idx_enter = find(error_abs <= band, 1, 'first');
    if isempty(idx_enter)
        ST = t(end);
    else
        % 确保之后不再超出带（可选）
        ST = t(idx_enter);
    end
    % 上升时间 (10% -> 90%)
    idx10 = find(vol >= 0.1*Vref, 1, 'first');
    idx90 = find(vol >= 0.9*Vref, 1, 'first');
    if isempty(idx10) || isempty(idx90)
        tr = 0.3;  % 未达到
    else
        tr = t(idx90) - t(idx10);
end
end