class Param():
    
    def __init__(self, args):
        
        self.hyper_param = self.get_hyper_parameters(args)

    def get_hyper_parameters(self, args):

        hyper_parameters = {

            'bert_model': "/home/sharing/disk1/lisongze_xiaolong/lisongze/bert/uncased_L-12_H-768_A-12",
            'num_train_epochs': 100,
            'num_labels': None,
            'max_seq_length': None, 
            'freeze_backbone_parameters': False,
            'feat_dim': 768,
            'warmup_proportion': 0.1,
            'lr': 0.00002, 
            'activation': 'relu',
            'train_batch_size': 128,
            'eval_batch_size': 64,
            'test_batch_size': 64,
            'wait_patient': 100,
            'warmup_proportion':0.1,
            'save_results': False,

            "scale": 1.5,
            "scale_ood": 1.4,
            "diversity_loss_weight": 0.1,
            "loss_type": "ce_and_div_drop-last-layer",
            "per_device_train_batch_size": 32,
            "per_device_eval_batch_size": 32,
            
           
            "weight_decay": 0.0001,
            "adam_beta1": 0.9,
            "adam_beta2": 0.98,
            "adv_k": 2,
            "adv_lr": 0.15,
            "adv_init_mag": 0.4,
            "adv_max_norm": 0.4,


            
            'supcont_pre_epoches': 100,
            'fitlog_dir': "./logs",
            'clip': 0.25,

            # 写死的参数
           
            'pad_to_max_length': True,  # 是否填充到最大长度
            'overwrite_cache': True,  # 是否覆盖缓存
            'num_hidden_layers':12,#/home/lisongze/Dynamic-Ensemble-for-OOD/run_main.py中BertConfig默认的
            'hidden_size':768,
            'hidden_dropout_prob':0.1,
            'batch_eval_metrics':False,
            'full_determinism':False,
            
            
        }

        if args.dataset == "banking":
            if args.known_cls_ratio == 0.25:
                hyper_parameters["queue_size"]=6500
            elif args.known_cls_ratio == 0.5:
                hyper_parameters["queue_size"]=8000
                hyper_parameters["top_k"]=30

        if args.dataset == "oos":
            hyper_parameters["queue_size"]=6500
            hyper_parameters["top_k"]=15


        return hyper_parameters