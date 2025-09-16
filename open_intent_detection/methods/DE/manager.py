import torch
import copy
import pandas as pd
import logging
from transformers.training_args import TrainingArguments
from tqdm import trange, tqdm
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.neighbors import LocalOutlierFactor
from utils.functions import restore_model, save_model
from utils.metrics import F_measure
from . import train_step_freelb, train_step_plain
from .my_trainer import SimpleTrainer
import transformers
from transformers import (
    AutoConfig,
    AutoTokenizer,
    set_seed, BertConfig,
)
from . import eval as my_eval


class DEManager:
    def __init__(self, args, data, model, logger_name = 'Detection'):

        self.logger = logging.getLogger(logger_name)

        self.set_model_optimizer(args, data, model)

        self.data = data 
        self.train_dataloader = data.dataloader.train_labeled_loader
        self.eval_dataloader= data.dataloader.eval_loader 
        self.test_dataloader = data.dataloader.test_loader

        self.tokenizer: transformers.PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
        args.bert_model,
        local_files_only=True,
        use_fast=True,
        
    )

        
        if not args.train:
            restore_model(self.model, args.model_output_dir)

    def set_model_optimizer(self, args, data, model):
        
        self.model = model.set_model(args, 'bert')  
        self.optimizer, self.scheduler = model.set_optimizer(self.model, data.dataloader.num_train_examples, args.train_batch_size, \
                args.num_train_epochs, args.lr, args.warmup_proportion)
        self.device = model.device


    def train(self, args, data):


        if args.adv_k > 0:
                train_step = train_step_freelb.FreeLB(
                    adv_k=args.adv_k,
                    adv_lr=args.adv_lr,
                    adv_init_mag=args.adv_init_mag,
                    adv_max_norm=args.adv_max_norm
                )
        else:
                train_step = train_step_plain.TrainStep()
        args.output_dir=str(args.output_dir)
        training_args = TrainingArguments(learning_rate=args.lr,
                                          per_device_train_batch_size=args.train_batch_size,
                                          per_device_eval_batch_size=args.eval_batch_size,
                                          weight_decay=args.weight_decay,
                                          adam_beta1=args.adam_beta1,
                                          adam_beta2=args.adam_beta2,
                                          output_dir= "./model_output/"
                                     
                                          )
        trainer = SimpleTrainer(
        data,
        supcont_pre_epoches=args.num_train_epochs,
        clip=args.clip,
        model_path_= None,  # 保存模型
        model=self.model,
        args=training_args,
        train_dataset=self.train_dataloader,
        eval_dataset=self.eval_dataloader,
        tokenizer= self.tokenizer,
        train_step=train_step,
        
    )
        # if training_args.do_train:
        trainer.train_ce_loss(args=args)
        # else:
        #     model.load_state_dict(torch.load(os.path.join(model_output_root, model_file_name)))
        #     model.to(training_args.device)

        
        
        # # TODO: remove
        # model_output_root = f'./model_output/tmp/{other_args.scale}_{other_args.scale_ood}'
        # if not os.path.exists(model_output_root):
        #     os.makedirs(model_output_root)



    def test(self, args, data, show=False):
        file_postfix = '_'.join([str(args.known_cls_ratio)]) + '.csv'
        model_output_root='/home/lisongze/TEXTOIR_z/open_intent_detection/methods/DE'
        valid_all_dataloader = self.eval_dataloader
        valid_dataloader = self.eval_dataloader
        #valid_dataloader = trainer.get_eval_dataloader(datasets['valid_seen'])
        train_dataloader = self.train_dataloader 
        test_dataloader = self.test_dataloader 

        model_forward_cache = {}

        kwargs = dict(
            
            model=self.model,
            root=model_output_root,
            file_postfix=file_postfix,
            dataset_name=args.dataset,
            device=args.device,
            num_labels=args.anum_labels,
            tuning='valid',
            scale_ind=args.scale,
            scale_ood=args.scale_ood,
            dataset=args.dataset,
            seed=args.seed,
            num_train_epochs=args.num_train_epochs,
            known_cls_ratio=args.known_cls_ratio,
            valid_dataloader=valid_dataloader,
            train_dataloader=train_dataloader,
            test_dataloader=test_dataloader,
            model_forward_cache=model_forward_cache
        )

        evaluator = my_eval.KnnEvaluator(**kwargs)
        evaluator.eval()
        # # evaluator = my_eval.MspEvaluator(**kwargs)
        # # evaluator.eval()
        # # evaluator = my_eval.MaxLogitEvaluator(**kwargs)
        # # evaluator.eval()
        # # evaluator = my_eval.EnergyEvaluator(temperature=1, **kwargs)
        # # evaluator.eval()
        # # evaluator = my_eval.EntropyEvaluator(**kwargs)
        # # evaluator.eval()
        # # evaluator = my_eval.OdinEvaluator(temperature=100, **kwargs)
        # # evaluator.eval()
        # # evaluator = my_eval.MahaEvaluator(**kwargs)
        # # evaluator.eval()
        evaluator = my_eval.LofCosineEvaluator(**kwargs)
        evaluator.eval()
        # evaluator = my_eval.LofEuclideanEvaluator(**kwargs)
        # evaluator.eval()
        test_results = {
        'F1-known': 1,
        'F1-open': 2,
        'F1':3 
    }

        return test_results










