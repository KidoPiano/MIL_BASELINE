import torch
import time
import numpy as np
from lifelines.utils import concordance_index 

def train_loop_survival(device, mil_model, loader, criterion, optimizer, scheduler, args):
    """
    生存分析训练循环
    criterion: 从 model_utils.py 获取，如果是生存任务，建议传入 'cox'
    """
    mil_model.train()
    start = time.time()
    
    # 从 yaml 配置中获取梯度累积步长
    grad_acc_steps = getattr(args.General, 'grad_acc_steps', 8) 
    
    epoch_loss = 0
    all_risk_scores = []
    all_events = []
    all_times = []
    
    # 梯度累积容器
    accumulated_risks = []
    accumulated_events = []
    
    optimizer.zero_grad()
    
    for i, data in enumerate(loader):
        # 数据解包: (特征, 事件状态, 生存时间)
        feat = data[0].to(device).float()
        event = data[1].to(device).float()
        time_val = data[2].to(device).float()
        
        # 模型前向传播 [1, 2]
        forward_return = mil_model(feat)
        logits = forward_return['logits'] 
        
        # --- 师兄的映射逻辑：(1, 2) -> (1, 1) ---
        # 计算风险分数：Logit_1 - Logit_0
        #risk_score = logits[:, 1] - logits[:, 0] 
        risk_score = logits
        accumulated_risks.append(risk_score)
        accumulated_events.append(event)
        
        # 记录用于计算 C-Index
        all_risk_scores.append(risk_score.detach().cpu().item())
        all_events.append(event.detach().cpu().item())
        all_times.append(time_val.detach().cpu().item())

        # 梯度累积：达到指定步数或遍历到最后样本时计算 Loss
        if (i + 1) % grad_acc_steps == 0 or (i + 1) == len(loader):
            batch_risks = torch.cat(accumulated_risks)
            batch_events = torch.cat(accumulated_events)
            
            # --- 损失函数逻辑 ---
            # 即使 criterion 传入的是 ce/bce，在生存模式下我们也强制使用 cox
            if criterion == 'cox' or True: 
                loss = cox_partial_likelihood(batch_risks, batch_events)
            
            if not torch.isnan(loss):
                # 损失按累积步数平均化
                loss = loss / grad_acc_steps
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * grad_acc_steps
            
            optimizer.zero_grad()
            accumulated_risks = []
            accumulated_events = []

    if scheduler is not None:
        scheduler.step()

    # 计算训练集 C-Index
    # risk越高生存时间越短，符合 lifelines 逻辑需加负号或正确排列
    c_index = concordance_index(all_times, -np.array(all_risk_scores), all_events)
    
    end = time.time()
    total_time = end - start
    
    return epoch_loss / len(loader), c_index, total_time

def val_loop_survival(device, mil_model, loader):
    """
    生存分析验证/测试循环
    """
    mil_model.eval()
    all_risk_scores = []
    all_events = []
    all_times = []
    
    with torch.no_grad():
        for i, data in enumerate(loader):
            feat = data[0].to(device).float()
            event = data[1].to(device).float()
            time_val = data[2].to(device).float()
            
            logits = mil_model(feat)['logits']
            
            # 保持一致的风险分数计算
            #risk_score = logits[:, 1] - logits[:, 0]  #这是以前的把2分类logits转为风险分数的方法，num_classes=1就可以直接用Logists了
            risk_score = logits
            
            all_risk_scores.append(risk_score.cpu().item())
            all_events.append(event.cpu().item())
            all_times.append(time_val.cpu().item())

    c_index = concordance_index(all_times, -np.array(all_risk_scores), all_events)
    
    # 返回格式对齐原作者的 val_metrics 字典
    metrics = {'c_index': c_index}
    return 0, metrics 

def cox_partial_likelihood(risks, events):
    """
    Cox Partial Likelihood 计算 (针对一个累积 Batch)
    """
    if events.sum() == 0:
        return torch.tensor(0.0, requires_grad=True).to(risks.device)
    
    # 按照风险分数排序（Cox Loss 核心需求）
    # 注意：这里假设输入的 risks 是连续的 Log-hazard
    hazard_ratio = torch.exp(risks)
    log_risk = torch.log(torch.cumsum(hazard_ratio, dim=0))
    uncensored_likelihood = risks - log_risk
    censored_likelihood = uncensored_likelihood * events
    loss = -torch.sum(censored_likelihood) / (events.sum() + 1e-7)
    return loss