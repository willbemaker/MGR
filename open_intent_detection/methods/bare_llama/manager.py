import torch
import logging
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from utils.metrics import F_measure
from utils.functions import get_prompt
from transformers import AutoTokenizer, AutoModelForCausalLM

class bareLlamaManager:
    
    def __init__(self, args, data, model, logger_name = 'Detection'):

        self.logger = logging.getLogger(logger_name)

        self.data = data

        model_id = "/home/sharing/disk2/lisongze/banking_freeze--overwrite_cache"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            output_hidden_states=True,
            output_scores=True
        )
        self.terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        ]
        self.device = self.model.device

        self.train_dataloader = data.dataloader.train_labeled_loader
        self.eval_dataloader = data.dataloader.eval_loader
        self.test_dataloader = data.dataloader.test_loader

    def train(self, args, data):  
        pass

    def get_outputs(self, args, data, mode = 'eval', get_feats = False, pre_train= False, delta = None):
        
        if mode == 'eval':
            dataloader = self.eval_dataloader
        elif mode == 'test':
            dataloader = self.test_dataloader
        elif mode == 'train':
            dataloader = self.train_dataloader

        total_labels = torch.empty(0,dtype=torch.long).to(self.device)
        total_preds = torch.empty(0,dtype=torch.long).to(self.device)

        examples = []
        for batch in self.train_dataloader:
            inputs, labels, label_ids = batch
            examples += [(inputs[i], labels[i]) for i in range(len(inputs))]
            if (len(examples) > 10):
                break
        
        for cnt, batch in enumerate(dataloader):
        # for batch in tqdm(dataloader, desc="Iteration"):
            inputs, labels, label_ids = batch
            preds = torch.zeros((len(labels),))
            label_ids = torch.Tensor([(data.known_label_list.index(label) if label in data.known_label_list else data.unseen_label_id) for label in labels])
            for i, text in enumerate(inputs):
                prompt = get_prompt([text], data.known_label_list, examples, args.dataset)
                input_ids = self.tokenizer.apply_chat_template(
                    prompt,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to(self.model.device)
                outputs = self.model.generate(
                    input_ids,
                    max_new_tokens=16,
                    eos_token_id=self.terminators,
                    do_sample=False,
                    pad_token_id=self.terminators[0]
                )
                response = outputs[0][input_ids.shape[-1]:]
                pred = self.tokenizer.decode(response, skip_special_tokens=True).replace(' ', '_')
                if pred != labels[i] and labels[i] != "<UNK>":
                    print(text, "////", pred, labels[i], cnt)
                try:
                    preds[i] = data.known_label_list.index(pred)
                except ValueError:
                    preds[i] = data.unseen_label_id
                
            total_preds = torch.cat((total_preds, preds.to(self.device)))
            total_labels = torch.cat((total_labels, label_ids.to(self.device)))

        y_pred = total_preds.cpu().numpy()
        y_true = total_labels.cpu().numpy()
        return y_true, y_pred

    def test(self, args, data, show=True):
        
        y_true, y_pred = self.get_outputs(args, data, mode = 'test')
        
        cm = confusion_matrix(y_true, y_pred)
        test_results = F_measure(cm)

        acc = round(accuracy_score(y_true, y_pred) * 100, 2)
        test_results['Acc'] = acc
        
        if show:
            self.logger.info("***** Test: Confusion Matrix *****")
            self.logger.info("%s", str(cm))
            self.logger.info("***** Test results *****")
            
            for key in sorted(test_results.keys()):
                self.logger.info("  %s = %s", key, str(test_results[key]))

        test_results['y_true'] = y_true
        test_results['y_pred'] = y_pred
        
        if args.method == 'DA-ADB':
            test_results['scale'] = args.scale

        return test_results

    def load_pretrained_model(self, pretrained_model):

        pretrained_dict = pretrained_model.state_dict()
        self.model.load_state_dict(pretrained_dict, strict=False)