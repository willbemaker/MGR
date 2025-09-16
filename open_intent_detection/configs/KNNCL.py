class Param():
    
    def __init__(self, args):
        
        self.hyper_param = self.get_hyper_parameters(args)

    def get_hyper_parameters(self, args):

        hyper_parameters = {

            'bert_model': "/home/sharing/disk1/lisongze_xiaolong/lisongze/bert/bert_cn",
            'num_train_epochs': 100,
            'num_labels': None,
            'max_seq_length': None, 
            'freeze_backbone_parameters': False,
            'feat_dim': 768,
            'warmup_proportion': 0.1,
            'lr': 1e-5, 
            'activation': 'relu',
            'train_batch_size': 128,
            'eval_batch_size': 64,
            'test_batch_size': 64,
            'wait_patient': 100,
            'warmup_proportion':0.1,

            'n_neighbors': 25,
            'contamination': 0.05,

            "temperature": 0.3,
            "contrastive_rate_in_training": 0.1,
            "top_k": 40,
            "positive_num":2,
            "clip": 0.25,
            "queue_size": 7500,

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