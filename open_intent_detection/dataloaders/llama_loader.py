import numpy as np
import torch
import logging
from transformers import BertTokenizer
from torch.utils.data import (DataLoader, RandomSampler, SequentialSampler, Dataset)
from .utils import InputFeatures, get_examples


class Llama_Loader:
    def __init__(self, args, base_attrs, logger_name = 'Detection'):
        self.logger = logging.getLogger(logger_name)
        self.train_examples, self.train_labeled_examples, self.train_unlabeled_examples  = get_examples(args, base_attrs, 'train')
        self.logger.info("Number of labeled training samples = %s", str(len(self.train_labeled_examples)))
        self.logger.info("Number of unlabeled training samples = %s", str(len(self.train_unlabeled_examples)))

        self.eval_examples = get_examples(args, base_attrs, 'eval')
        self.logger.info("Number of evaluation samples = %s", str(len(self.eval_examples)))

        self.test_examples = get_examples(args, base_attrs, 'test')
        self.logger.info("Number of testing samples = %s", str(len(self.test_examples)))
        self.base_attrs = base_attrs
        self.init_loader(args)
        

    def init_loader(self, args):
        
        self.train_labeled_loader = get_loader(self.train_labeled_examples, args, self.base_attrs['label_list'], 'train_labeled', sampler_mode = 'random')
        self.train_unlabeled_loader = get_loader(self.train_unlabeled_examples, args, self.base_attrs['label_list'], 'train_unlabeled', sampler_mode = 'sequential')
        self.eval_loader = get_loader(self.eval_examples, args, self.base_attrs['label_list'], 'eval', sampler_mode = 'sequential')
        self.test_loader = get_loader(self.test_examples, args, self.base_attrs['label_list'], 'test', sampler_mode = 'sequential')
        self.num_train_examples = len(self.train_labeled_examples)


def get_loader(examples, args, label_list, mode, sampler_mode = 'sequential'):

    data = []
    for ex in examples:
        data.append((ex.text_a, ex.label, args.label_list.index(ex.label)))
    data = TextDataset(data)

    if sampler_mode == 'random':
        sampler = RandomSampler(data)
    elif sampler_mode == 'sequential':
        sampler = SequentialSampler(data)

    if mode == 'train_labeled':   
        dataloader = DataLoader(data, sampler = sampler, batch_size = args.train_batch_size)    

    else:
        if mode == 'train_unlabeled':
            dataloader = DataLoader(data, sampler=sampler, batch_size = args.train_batch_size)    
        elif mode == 'eval':
            dataloader = DataLoader(data, sampler=sampler, batch_size = args.eval_batch_size)    
        elif mode == 'test':
            dataloader = DataLoader(data, sampler=sampler, batch_size = args.test_batch_size)    
    
    return dataloader

class TextDataset(Dataset):
    def __init__(self, data):
        self.data = list(data)
    def __getitem__(self, index):
        return self.data[index]
    def __len__(self):
        return len(self.data)