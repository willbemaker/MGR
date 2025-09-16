
import sys
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from torch import nn
sys.path.append(".")
sys.path.append("../")
sys.path.append("../../")
import os
import random
import numpy as np
import json

class OOD_generator:
    def __init__(self):
        model_id = "/home/sharing/disk1/pretrained_embedding/Meta-Llama-3-8B-Instruct"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )

    def get_model_generate(self, system_msg, user_msg, max_new_tokens=16):

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)

        terminators = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        ]


        outputs = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            attention_mask=torch.ones_like(input_ids),
            eos_token_id=terminators,
            pad_token_id=terminators[0],
            do_sample=False,
            temperature=0,
            top_p=0,
        )
        response = outputs[0][input_ids.shape[-1]:]
        return self.tokenizer.decode(response, skip_special_tokens=True)

# for i in range(0, 5):
#     print(get_model_generate("""
#                          Task:
#                          You are an excellent scriptwriter. The scene is a bank. The roles are a bank clerk and a customer. You are making up a conversation between them with at most 5 sentences. 
#                          You should output strictly in the following format: 
                         
#                          <output>
#                          Clerk: ...
#                          Customer: ...
#                          Clerk: ...
#                          Customer: ...
#                          Clerk: ...
#                          and so on until the end of the conversation
#                          </output>

#                          Here is an example: 
#                          <output>
#                          Clerk: Good morning, how can I help you today?
#                          Customer: Hi, I'm here to deposit a check from my grandmother's estate. Can you help me with that?
#                          Clerk: Of course, I'd be happy to assist you. Can you please show me the check and the necessary documents?
#                          Customer: Sure thing. (hands over the check and documents) And can you also help me open a new account for my inheritance?
#                          Clerk: Absolutely. Let me just check a few things and we'll get everything set up for you.
#                          </output>
#                          """, 
#                    "Please make up the conversation without extra charaters", 300))
#     print("\n\n")

    def generate_labels(self, known_labels):

        cnt = 0
        while True:
            response = self.get_model_generate("""
Task:
You are given some phrases and a natural number X. You should guess the scene that most related to them, and output X more phrases in the scene. 
You should output strictly in the following format of json. You should output without any extra characters. 
{
    "scene": "...",
    "new phrases": ["xxx", "yyy", "zzz", ...]
}
    
Here is an example. 
User: ["buy one-way ticket", "ask departure time", "check the baggage"], 4
Your response: 
{
"scene": "airport",
"new phrases": ["ask arrival time", "buy round-way ticket", "return a ticket", "ask current time"]
}
""", 
                        f"{known_labels}, {len(known_labels)}", len(known_labels) * 10)
            try:
                response = json.loads(response)
                scene = response["scene"]
                new_labels = response["new phrases"]
            except:
                cnt += 1
                if cnt > 10:
                    print("generate_labels ERROR!!!")
                    exit(0)
                continue
            break

        return scene, new_labels

    def generate_text(self, scene, label, samples):

        cnt = 0
        samples_str = '\n'.join([f"Sample {index + 1}: \nlabel: {sample[1]}\ntext: {sample[0]}\n" for index, sample in enumerate(samples)])
        response = self.get_model_generate(f"""
Task:
You are given a label in the scene of {scene}. You should generate a new sentence with respect to the given label. The user will give some samples to help you understand the scene and the relationship between labels and sentences.
Your output should be a string enclosed in "" without any extra characters.

Here are {len(samples)} examples: 
{samples_str}
""",
        f"label: {label}\ntext: ", 32)
        if response[0] == '\"':
            response = response[1:]
        if response[-1] == '\"':
            response = response[:-1]
        return response
    
    # samples: list[tuple(str, str)], the tuple is the pair of (text, label)]
    def generate_ood(self, samples, num):
        known_labels = list(set([label for text, label in samples]))
        scene, new_labels = self.generate_labels(known_labels)
        res = []
        for generating in range(0, num):
            label = random.choice(new_labels)
            res.append((self.generate_text(scene, label, random.sample(samples, 5)), label))
        return res