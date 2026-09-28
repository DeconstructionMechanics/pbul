import argparse
import json
import os
import string
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import copy
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging
logging.disable_progress_bar()
from transformers import AutoModel
from sklearn.cluster import KMeans

from utils import *


parser = argparse.ArgumentParser(description="My script description")
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--max_len", type=int, default=1000)
parser.add_argument("--do_sample", type=int, default=1)
parser.add_argument("--T", type=float, default=0.2)
parser.add_argument("--ds", type= str, default='math')
parser.add_argument("--subset", type=int, default=0)
parser.add_argument("--model", type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct', help='meta-llama/Meta-Llama-3.1-8B-Instruct, Qwen/Qwen2.5-7B-Instruct, mistralai/Mistral-7B-Instruct-v0.3, meta-llama/Meta-Llama-3.1-70B-Instruct, Qwen/Qwen2.5-14B-Instruct')
parser.add_argument("--num_samples", type=int, default=10)
parser.add_argument("--sc_rollout", type=int, default=20)
parser.add_argument("--sc_threshold", type=float, default=0.7)
parser.add_argument("--resample_n_rollout", type=int, default=20)
parser.add_argument("--resample_T", type=float, default=1.0)
parser.add_argument("--resample_max_len", type=int, default=100)
args = parser.parse_args()



load_filename = f'results/compare_record/' + str(args.num_samples) + '_' + args.ds + '_' + str(args.subset) + '_' + args.model.split('/')[-1].strip() + '_' + str(args.T) + '_' + str(args.seed) + '_correct'
save_filename = f'results/{os.path.splitext(os.path.basename(__file__))[0]}/' + str(args.num_samples) + '_' + args.ds + '_' + str(args.subset) + '_' + args.model.split('/')[-1].strip() + '_' + str(args.T) + '_' + str(args.seed)
os.makedirs(os.path.dirname(save_filename), exist_ok=True)







model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(args.model)
tokenizer.pad_token = tokenizer.eos_token

def continuation_resample(messages, n_rollout, temperature, max_tokens, tokenizer, model):
    # continue_final_message keeps response_prefix as the (unterminated) start of the assistant turn
    # instead of closing it and opening a fresh one, so generation resamples continuations of
    # response_prefix itself rather than a brand new reply.
    prompt_text = tokenizer.apply_chat_template(messages, continue_final_message=True, tokenize=False)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    _, continuations, _ = hf_sample(model, tokenizer, prompt_ids, n_rollout, temperature, max_tokens, args.seed)
    return continuations



def judge_continuation_correctness_batch(question, answer, response_prefix, continuations, api_model="gpt-5.6-sol"):
    empty_continuation_judge_reply = ''
    empty_continuation_judge_bool = None
    if '' in continuations:
        user_prompt = (
            "Are the two final results the same? Only focus on the final results and only answer Yes or No. Do not explain. "
            "If the first answer is incomplete, answer No.\n" + "Question:\n" + question + "\n\nAnswer 1. " + response_prefix + '\n\nAnswer 2. ' + answer
        )
        empty_continuation_judge_reply = api_inference(user_prompt, api_model)
        empty_continuation_judge_bool = 'no' not in empty_continuation_judge_reply.lower()

    user_prompts = []
    for continuation in continuations:
        if continuation == '':
            continue
        user_prompt = (
            "Question:\n" + question + "\n\n"
            "Incomplete response to this question:\n" + response_prefix + "\n\n"
            "Here is one step continuation of the incomplete response:\n" + continuation + "\n\n"
            "Please judge whether this continuation is correct based on the given incomplete response.\n"
            "If the prior response contains mistakes, please ignore them, "
            "and focus on whether the continuation is correctly deduced from given prefix, or whether the continuation contains intrinsic flaws.\n"
            "Since this is only a one step continuation, the response could be still incomplete, please do not treat incompleteness as incorrectness.\n"
            "Please first give your reasons, then provide your final judgement in a new line with format: Judgement: <Yes | No>"
        )
        user_prompts.append(user_prompt)
    judge_replies = parallel_api_inference(user_prompts, api_model, max_retries=5, max_workers=8)
    judge_bools = []
    for i, judge_reply in enumerate(judge_replies):
        last_line = judge_reply.strip().splitlines()[-1]
        if 'no' in last_line.lower():
            judge_bools.append(False)
        else:
            judge_bools.append(True)

    final_judge_replies, final_judge_bools = [], []
    for continuation in continuations:
        if continuation == '':
            final_judge_replies.append(empty_continuation_judge_reply)
            final_judge_bools.append(empty_continuation_judge_bool)
        else:
            final_judge_replies.append(judge_replies.pop(0))
            final_judge_bools.append(judge_bools.pop(0))
    return final_judge_replies, final_judge_bools






record_json = json.load(open(load_filename + '.json', 'r'))
record_json["args"] = vars(args)

method_name_func_list = [
    ("- log_prob", max),
    ("entropy", max),
    ("tokur_eu", max),
    ("log_rand_pert", max),
    ("l_inf_pert", max)
]
record_json['method_name_func_list'] = [f"{x_name} {aggregation_method.__name__}" for x_name, aggregation_method in method_name_func_list]

for record_json_dict in record_json['data']:
    step_id_to_examine = set()
    for x_name, aggregation_method in method_name_func_list:
        if x_name not in record_json_dict['x_names']:
            continue
        x_idx = record_json_dict['x_names'].index(x_name)
        x_list = record_json_dict['x'][x_idx]
        x_step_list = []
        for step_i in range(len(record_json_dict['step_token_id_start_list'])):
            step_token_id_start = record_json_dict['step_token_id_start_list'][step_i]
            step_token_id_end = (
                record_json_dict['step_token_id_start_list'][step_i + 1]
                if step_i + 1 < len(record_json_dict['step_token_id_start_list'])
                else len(record_json_dict['tokens'])
            )
            x_step_list.append(aggregation_method(x_list[step_token_id_start: step_token_id_end]))

        step_k = max(5, round(0.2 * len(record_json_dict['step_token_id_start_list'])))
        top3_step_id = sorted(range(len(x_step_list)), key=lambda i: x_step_list[i], reverse=True)[:step_k]
        step_id_to_examine.update(top3_step_id)

    step_id_to_examine = list(step_id_to_examine)
    record_json_dict['step_id_to_examine'] = step_id_to_examine

    output_text_step_list = record_json_dict['step_str_list']
    record_resample_info = []
    for resample_step_id in step_id_to_examine:
        record_resample_info_dict = {'resample_step_id': resample_step_id}

        response_prefix = ''.join(output_text_step_list[:resample_step_id])
        messages = copy.deepcopy(record_json_dict["messages"])
        messages.append({"role": "assistant", "content": response_prefix})
        record_resample_info_dict['response_prefix'] = response_prefix
        
        continuations = continuation_resample(messages, args.resample_n_rollout, args.resample_T, args.resample_max_len, tokenizer, model)
        record_resample_info_dict['continuations'] = continuations
        step_continuations = []
        for continuation in continuations:
            continuation_step_list = step_split(continuation)
            if len(continuation_step_list) > 0:
                step_continuations.append(continuation_step_list[0])
            else:
                step_continuations.append("")
        record_resample_info_dict['step_continuations'] = step_continuations
        judge_replies, judge_bools = judge_continuation_correctness_batch(record_json_dict['question'], record_json_dict['answer'], response_prefix, step_continuations, api_model="gpt-5.6-sol")
        record_resample_info_dict['judge_replies'] = judge_replies
        record_resample_info_dict['judge_bools'] = judge_bools
        record_resample_info_dict['risk_score'] = (1 - sum(judge_bools) / len(judge_bools)) if judge_bools else 0
        record_resample_info.append(record_resample_info_dict)
    record_json_dict['record_resample_info'] = record_resample_info
    
    with open(save_filename + '.json', 'w') as json_file:
        json.dump(record_json, json_file, indent=4)

