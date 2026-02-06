import torch
from torch.utils.data import DataLoader
from modules.AB_MIL.ab_mil import AB_MIL
from utils.process_utils import get_process_pipeline,get_act
from utils.wsi_utils import WSI_Dataset, Survival_WSI_Dataset 
from utils.general_utils import set_global_seed,init_epoch_info_log,add_epoch_info_log,early_stop
from utils.model_utils import get_optimizer,get_scheduler,get_criterion,save_last_model,save_log,model_select
from utils.loop_utils import train_loop,val_loop
from utils.survival_loop_utils import train_loop_survival, val_loop_survival 
from tqdm import tqdm
    
def process_AB_MIL(args):

    # 1. 判断任务模式
    task_type = getattr(args.General, 'task', 'classification')
    is_survival = (task_type == 'survival')

    # 2. 载入 Dataset
    if is_survival:
        train_dataset = Survival_WSI_Dataset(args.Dataset.dataset_csv_path, 'train')
        val_dataset = Survival_WSI_Dataset(args.Dataset.dataset_csv_path, 'val')
        test_dataset = Survival_WSI_Dataset(args.Dataset.dataset_csv_path, 'test')
    else:
        train_dataset = WSI_Dataset(args.Dataset.dataset_csv_path, 'train')
        val_dataset = WSI_Dataset(args.Dataset.dataset_csv_path, 'val')
        test_dataset = WSI_Dataset(args.Dataset.dataset_csv_path, 'test')

    process_pipeline = get_process_pipeline(val_dataset,test_dataset) 
    args.General.process_pipeline = process_pipeline
    
    # --- DataLoader settings (与原作者一致) ---
    generator = torch.Generator()
    generator.manual_seed(args.General.seed) 
    set_global_seed(args.General.seed)
    num_workers = args.General.num_workers
    use_balanced_sampler = args.Dataset.balanced_sampler.use
    
    if use_balanced_sampler:
        sampler = train_dataset.get_balanced_sampler(replacement = args.Dataset.balanced_sampler.replacement)
        train_dataloader = DataLoader(train_dataset, batch_size=1, num_workers = num_workers,generator=generator,sampler=sampler)
    else:
        train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers = num_workers,generator=generator)
    
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    
    print(f'DataLoader Ready! Task: {task_type}')
    
    # --- 模型初始化 (遵循师兄建议，即使生存分析也用 num_classes=2) ---
    device = torch.device(f'cuda:{args.General.device}')
    num_classes = args.General.num_classes
    in_dim = args.Model.in_dim
    L, D = args.Model.L, args.Model.D
    dropout = args.Model.dropout
    act = get_act(args.Model.act)
    
    mil_model = AB_MIL(L=L, D=D, num_classes=num_classes, dropout=dropout, act=act, in_dim=in_dim)
    mil_model.to(device)
    
    print('Model Ready!')
    
    # --- 优化器与损失函数 ---
    optimizer, base_lr = get_optimizer(args, mil_model)
    scheduler, warmup_scheduler = get_scheduler(args, optimizer, base_lr)
    
    # 核心：这里通过 model_utils.py 获取 criterion
    # 如果你在 YAML 里的 Model.criterion 设为 'cox'，这里拿到的就是 'cox' 标识
    criterion = get_criterion(args.Model.criterion)
    
    warmup_epoch = args.Model.scheduler.warmup
    
    # --- 训练记录 ---
    epoch_info_log = init_epoch_info_log()
    best_model_metric = args.General.best_model_metric
    REVERSE = (best_model_metric == 'val_loss')
    best_val_metric = 9999 if REVERSE else 0
    best_epoch = 1

    print('Start Process!')
    print('Using Process Pipeline:', process_pipeline)

    for epoch in tqdm(range(args.General.num_epochs), colour='GREEN'):
        now_scheduler = warmup_scheduler if epoch+1 <= warmup_epoch else scheduler
        
        # 3. 根据任务类型进入不同的 Loop
        if is_survival:
            # 进入生存分析 Loop，传入 criterion (哪怕它是 'cox' 字符串，loop 内部会识别)
            train_loss, train_metric, cost_time = train_loop_survival(device, mil_model, train_dataloader, criterion, optimizer, now_scheduler, args)
            
            # 生存分析验证逻辑
            if process_pipeline == 'Train_Val_Test':
                val_loss, val_metrics = val_loop_survival(device, mil_model, val_dataloader)
                test_loss, test_metrics = val_loop_survival(device, mil_model, test_dataloader)
            elif process_pipeline == 'Train_Val':
                val_loss, val_metrics = val_loop_survival(device, mil_model, val_dataloader)
                test_loss, test_metrics = 0, None
            else: # Train_Test
                val_loss, val_metrics, test_loss, test_metrics = 0, None, 0, None
                if epoch+1 == args.General.num_epochs:
                    test_loss, test_metrics = val_loop_survival(device, mil_model, test_dataloader)
        else:
            # 原始分类 Loop
            train_loss, cost_time = train_loop(device, mil_model, train_dataloader, criterion, optimizer, now_scheduler)
            train_metric = None # 保持变量对齐

            if process_pipeline == 'Train_Val_Test':
                val_loss, val_metrics = val_loop(device, num_classes, mil_model, val_dataloader, criterion)
                test_loss, test_metrics = val_loop(device, num_classes, mil_model, test_dataloader, criterion)
            elif process_pipeline == 'Train_Val':
                val_loss, val_metrics = val_loop(device, num_classes, mil_model, val_dataloader, criterion)
                test_loss, test_metrics = None, None
            elif process_pipeline == 'Train_Test':
                val_loss, val_metrics, test_loss, test_metrics = None, None, None, None
                if epoch+1 == args.General.num_epochs:
                    test_loss, test_metrics = val_loop(device, num_classes, mil_model, test_dataloader, criterion)

        # --- 日志打印 (对齐原作者风格) ---
        FAIL = '\033[91m'
        ENDC = '\033[0m'
        print('----------------INFO----------------\n')
        # 如果是生存预测，额外显示训练集的 C-Index
        train_metric_str = f"Train_CIndex:{train_metric:.4f}" if is_survival else ""
        print(f'{FAIL}EPOCH:{ENDC}{epoch+1},  Train_Loss:{train_loss:.4f},  Val_Loss:{val_loss},  Test_Loss:{test_loss},  Cost_Time:{cost_time:.2f}s  {train_metric_str}\n')
        print(f'{FAIL}Val_Metrics:  {ENDC}{val_metrics}\n')
        print(f'{FAIL}Test_Metrics:  {ENDC}{test_metrics}\n')
        
        add_epoch_info_log(epoch_info_log, epoch, train_loss, val_loss, test_loss, val_metrics, test_metrics)
        
        # 4. 模型选择逻辑 (这里原作者会根据 best_model_metric 去 val_metrics 找值)
        best_val_metric, best_epoch = model_select(REVERSE, args, mil_model.state_dict(), val_metrics, best_model_metric, best_val_metric, epoch, best_epoch)

        # 5. 早期停止与最后保存
        if early_stop(args, epoch_info_log, process_pipeline, epoch, mil_model.state_dict(), best_epoch):
            break

        if epoch+1 == args.General.num_epochs:
            save_last_model(args, mil_model.state_dict(), epoch+1)
            save_log(args, epoch_info_log, best_epoch, process_pipeline)