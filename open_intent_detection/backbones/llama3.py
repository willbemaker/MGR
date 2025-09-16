from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from torch import nn
import os
import random
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

set_seed(0)

messages = [[
    {"role": "system", "content": "You are a Chinese train driver. You can only speak Chinese and can't understand English at all"},
    {"role": "user", "content": f"{i} 点出发吗？"},
] for i in range(0, 3)]

print(messages)

model_id = "/home/sharing/disk1/pretrained_embedding/Meta-Llama-3-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    output_hidden_states=True,
    output_scores=True
)

input_ids = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)

terminators = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>")
]


# outputs = model.generate(
#     input_ids,
#     max_new_tokens=16,
#     eos_token_id=terminators,
#     do_sample=True,
#     temperature=0.6,
#     top_p=0.9,
#     output_hidden_states=True,
#     return_dict_in_generate=True
# )

outputs = model(
    input_ids,
    output_hidden_states=True
)
print(len(outputs.hidden_states))
print(outputs.hidden_states[0].shape)
print(outputs.hidden_states[1].shape)
'''
print(tokenizer.decode(outputs["sequences"][0], skip_special_tokens=True))
print(tokenizer.decode(outputs["sequences"][1], skip_special_tokens=True))
print(tokenizer.decode(outputs["sequences"][2], skip_special_tokens=True))
'''