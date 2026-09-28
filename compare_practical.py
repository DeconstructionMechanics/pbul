
import argparse
import json
import os
import string
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging
logging.disable_progress_bar()
from transformers import AutoModel
from sklearn.cluster import KMeans
from statistics import mean
import random

from utils import *


parser = argparse.ArgumentParser(description="My script description")
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--max_len", type=int, default=1000)
parser.add_argument("--do_sample", type=int, default=1)
parser.add_argument("--T", type=float, default=0.2)
parser.add_argument("--ds", type= str, default='math')
parser.add_argument("--subset", type=int, default=0)
parser.add_argument("--model", type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct', help='meta-llama/Meta-Llama-3.1-8B-Instruct, Qwen/Qwen2.5-7B-Instruct, mistralai/Mistral-7B-Instruct-v0.3, meta-llama/Meta-Llama-3.1-70B-Instruct, Qwen/Qwen2.5-14B-Instruct')
parser.add_argument("--num_samples", type=int, default=120)
parser.add_argument("--sc_rollout", type=int, default=10)
parser.add_argument("--sc_threshold", type=float, default=0.7)
parser.add_argument("--rand_pert_sigma", type=float, default=0.001)
parser.add_argument("--adv_pert_epsilon", type=float, default=1e-4)
parser.add_argument("--sysprompt_id", type=int, default=1)
parser.add_argument("--filename_suffix", type=str, default='')
args = parser.parse_args()

API_MODEL = 'gpt-5.6-sol'

save_filename = f'results/{os.path.splitext(os.path.basename(__file__))[0]}/' + str(args.num_samples) + '_' + args.ds + '_' + str(args.subset) + '_' + args.model.split('/')[-1].strip() + '_' + str(args.T) + '_' + str(args.seed)
save_filename += args.filename_suffix
os.makedirs(os.path.dirname(save_filename), exist_ok=True)

model_name = args.model
model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token


if args.ds == 'math':
    subset_lst = ['algebra', 'counting_and_probability', 'number_theory', 'precalculus', 'intermediate_algebra', 'prealgebra']
    ds = load_dataset("EleutherAI/hendrycks_math", subset_lst[args.subset], split="test")
elif args.ds == 'gsm8k':
    ds = load_dataset("openai/gsm8k", "main", split = 'test')
elif args.ds == 'bbh':
    subset_lst = ['logical_deduction_five_objects',
                'tracking_shuffled_objects_five_objects',
                'web_of_lies',
                'logical_deduction_three_objects',
                'logical_deduction_seven_objects',
                'tracking_shuffled_objects_three_objects',
                'tracking_shuffled_objects_seven_objects',
                'formal_fallacies',
                'navigate',
                'temporal_sequences',
                'reasoning_about_colored_objects',
                ]
    ds = load_dataset("lukaemon/bbh", subset_lst[args.subset], split = 'test')
ds = ds.shuffle(seed=args.seed)

system_prompt_candidates = [
    "",
    "You are a helpful assistant.",
    "You are a careful and rigorous reasoner.",
    "You are an expert problem solver in mathematics and logical reasoning."
    "Solve the problem step by step.",
]
system_prompt = system_prompt_candidates[args.sysprompt_id]








def ccp_integration(x_list):
    sentence_consistancy_score = 1
    for score in x_list:
        sentence_consistancy_score *= (1 - score)
    sentence_consistancy_score = 1 - sentence_consistancy_score
    return sentence_consistancy_score

def tokensar_integration(x_list):
    return sum(x_list)

def get_mid_value(x_list):
    return x_list[len(x_list) // 2]

def rand_step_score(x_list):
    return [random.random() for x in x_list]

method_name_func_list = [
    # ("- log_prob", len),
    ("- log_prob", rand_step_score),
    ("- log_prob", max),
    ("entropy", max),
    # ("prob_margin", max),
    ("tokur_eu", max),
    # ("- log_prob", mean),
    # ("entropy", mean),
    # ("prob_margin", mean),
    # ("tokur_eu", mean),
    ("CCP", ccp_integration),
    ("TokenSAR", tokensar_integration),
    # ("gbu", get_mid_value),
    ("log_rand_pert", max),
    ("l_inf_pert", max)
]





# TokUR (token-level uncertainty via low-rank perturbation of q_proj/k_proj): per-model calibrated
# perturbation hyperparameters, falling back to this default for any model not explicitly tuned.
TOKUR_DEFAULT_CFG = {"sigma": 1e-3, "rank": 8, "num_perturb": 2}
TOKUR_MODEL_CFG = {
    "meta-llama/Meta-Llama-3.1-8B-Instruct": {"sigma": 1e-3, "rank": 8, "num_perturb": 2},
    "nvidia/OpenMath2-Llama3.1-8B": {"sigma": 1e-3, "rank": 8, "num_perturb": 2},
    "Qwen/Qwen2.5-7B-Instruct": {"sigma": 1e-3, "rank": 8, "num_perturb": 2},
    "mistralai/Mistral-7B-Instruct-v0.3": {"sigma": 1e-3, "rank": 8, "num_perturb": 2},
}


def _collect_qk_proj_layers(m):
    model_type = getattr(m.config, "model_type", "")
    if model_type not in {"llama", "qwen2", "mistral"}:
        raise ValueError(f"Unsupported model_type for TokUR: {model_type}")
    if not hasattr(m, "model") or not hasattr(m.model, "layers"):
        raise ValueError("Expected `model.layers` structure for TokUR perturbation.")

    qk_layers = []
    for blk in m.model.layers:
        attn = blk.self_attn
        if not hasattr(attn, "q_proj") or not hasattr(attn, "k_proj"):
            raise ValueError("Expected attention projections `q_proj` and `k_proj`.")
        if not isinstance(attn.q_proj, nn.Linear) or not isinstance(attn.k_proj, nn.Linear):
            raise ValueError("TokUR expects nn.Linear q_proj/k_proj layers.")
        qk_layers.append(attn.q_proj)
        qk_layers.append(attn.k_proj)
    return qk_layers


def _build_layer_basis(layer, rank):
    w = layer.weight.detach()
    out_f, in_f = w.shape
    r = max(1, min(rank, out_f, in_f))
    u, _, _ = torch.linalg.svd(w.float(), full_matrices=False)
    return u[:, :r].contiguous()


def _init_tokur_perturb_state(m, cfg):
    qk_layers = _collect_qk_proj_layers(m)
    state = []
    for layer in qk_layers:
        basis = _build_layer_basis(layer, cfg["rank"])
        state.append(
            {
                "layer": layer,
                "basis": basis,
                "in_features": layer.in_features,
                "weight_dtype": layer.weight.dtype,
                "weight_device": layer.weight.device,
                "sigma": cfg["sigma"],
            }
        )
    return state


@torch.no_grad()
def _apply_low_rank_perturbation(perturb_state):
    sampled_eps = []
    for info in perturb_state:
        basis = info["basis"]
        eps = torch.randn(
            (info["in_features"], basis.shape[1]),
            device=info["weight_device"],
            dtype=torch.float32,
        ) * info["sigma"]
        delta = torch.matmul(basis, eps.transpose(0, 1)).to(dtype=info["weight_dtype"])
        info["layer"].weight.add_(delta)
        sampled_eps.append(eps)
    return sampled_eps


@torch.no_grad()
def _remove_low_rank_perturbation(perturb_state, sampled_eps):
    for info, eps in zip(perturb_state, sampled_eps):
        basis = info["basis"]
        delta = torch.matmul(basis, eps.transpose(0, 1)).to(dtype=info["weight_dtype"])
        info["layer"].weight.sub_(delta)


tokur_cfg = TOKUR_MODEL_CFG.get(args.model, TOKUR_DEFAULT_CFG)
tokur_perturb_state = _init_tokur_perturb_state(model, tokur_cfg)






def sample_rollouts(messages, n_rollout, rollout_temperature, seed):
    '''
    use naive huggingface inference (one model.generate per rollout) on given input messages about one question

    return: prompt_ids (list of int, tokenized prompt shared by every rollout), output_text_list
    (list of str, n_rollout stochastic samples), output_token_ids_list (list of list of int, 1-1
    with output_text_list -- lets callers rebuild the exact generated sequence
    prompt_ids + output_token_ids_list[i] for a HF forward pass without retokenizing the decoded
    text) and output_text_finished_list (list of bool, whether each response finished (hit the eos
    token) rather than being cut off by args.max_len).
    seed is provided to control randomness.
    '''
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    output_token_ids_list, output_text_list, output_text_finished_list = hf_sample(
        model, tokenizer, prompt_ids, n_rollout, rollout_temperature, args.max_len, seed
    )
    return prompt_ids, output_text_list, output_token_ids_list, output_text_finished_list



def model_reflect_vanilla(question, step_str_list, verbose=False):
    def _infer_model(messages):
        # generate a single revised response from the HF `model` (same open-source model under test)
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        input_ids = torch.tensor([prompt_ids], device=model.device)
        with torch.no_grad():
            generated = model.generate(
                input_ids,
                do_sample=bool(args.do_sample),
                temperature=args.T,
                top_p=1.0,
                max_new_tokens=args.max_len,
                pad_token_id=tokenizer.eos_token_id,
            )
        response_ids = generated[0, input_ids.shape[-1]:]
        return tokenizer.decode(response_ids, skip_special_tokens=True)


    feedback_prompt = (
        "Check your previous response for specific reasoning errors. If you cannot identify a clear error, reply only: 'No error'; "
        "do not invent issues or suggest correctness irrelevant improvements."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": ''.join(step_str_list)},
        {"role": "user", "content": feedback_prompt}
    ]
    step_analysis = _infer_model(messages)
    if verbose:
        print("<step_analysis>")
        print(step_analysis)
        print("</step_analysis>")

    reflect_prompt = (
        "Based on your feedback, revise your response."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": ''.join(step_str_list)},
        {"role": "user", "content": feedback_prompt},
        {"role": "assistant", "content": step_analysis},
        {"role": "user", "content": reflect_prompt}
    ]
    revised_response = _infer_model(messages)

    return revised_response


def model_reflect_steps(question, step_str_list, uncertain_step_ids, verbose=False):
    def _infer_model(messages):
        # generate a single revised response from the HF `model` (same open-source model under test)
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        input_ids = torch.tensor([prompt_ids], device=model.device)
        with torch.no_grad():
            generated = model.generate(
                input_ids,
                do_sample=bool(args.do_sample),
                temperature=args.T,
                top_p=1.0,
                max_new_tokens=args.max_len,
                pad_token_id=tokenizer.eos_token_id,
            )
        response_ids = generated[0, input_ids.shape[-1]:]
        return tokenizer.decode(response_ids, skip_special_tokens=True)


    numbered_steps = "\n".join(f"[step {i + 1}] {step_str}" for i, step_str in enumerate(step_str_list))
    uncertain_steps_str = ", ".join(f"[step {step_id + 1}]" for step_id in uncertain_step_ids)
    feedback_prompt = (
        "Check your previous response for specific reasoning errors. If you cannot identify a clear error, reply only: 'No error'; "
        "do not invent issues or suggest correctness irrelevant improvements. "
        f"Pay more attention to the following steps: {uncertain_steps_str}."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": numbered_steps},
        {"role": "user", "content": feedback_prompt}
    ]
    step_analysis = _infer_model(messages)
    if verbose:
        print("<step_analysis>")
        print(step_analysis)
        print("</step_analysis>")

    reflect_prompt = (
        "Based on your feedback, revise your response."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": numbered_steps},
        {"role": "user", "content": feedback_prompt},
        {"role": "assistant", "content": step_analysis},
        {"role": "user", "content": reflect_prompt}
    ]
    revised_response = _infer_model(messages)

    return revised_response


def model_reflect(question, step_str_list, uncertain_step_ids):
    if len(uncertain_step_ids) <= 0:
        return model_reflect_vanilla(question, step_str_list)
    else:
        return model_reflect_steps(question, step_str_list, uncertain_step_ids)




def model_gtfeedback_reflect(question, step_str_list, uncertain_step_ids, api_model="gpt-5.6-sol", verbose=False):
    def _infer_model(messages):
        # generate a single revised response from the HF `model` (same open-source model under test)
        prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        input_ids = torch.tensor([prompt_ids], device=model.device)
        with torch.no_grad():
            generated = model.generate(
                input_ids,
                do_sample=bool(args.do_sample),
                temperature=args.T,
                top_p=1.0,
                max_new_tokens=args.max_len,
                pad_token_id=tokenizer.eos_token_id,
            )
        response_ids = generated[0, input_ids.shape[-1]:]
        return tokenizer.decode(response_ids, skip_special_tokens=True)

    

    numbered_steps = "\n".join(f"[step {i + 1}] {step_str}" for i, step_str in enumerate(step_str_list))
    uncertain_steps_str = ", ".join(f"[step {step_id + 1}]" for step_id in sorted(uncertain_step_ids))
    # feedback_prompt = (
    #     "Question:\n" + question + "\n\n"
    #     "Reasoning:\n" + numbered_steps + "\n\n"
    #     f"Check only {uncertain_steps_str} one by on for specific and clear reasoning errors inside each step. If you cannot identify a clear error, reply only: 'No error'; "
    #     "otherwise, provide a brief feedback for the step, including the error analysis and suggestion to correct."
    #     f"Read uncertain steps {uncertain_steps_str} one by one, and check whether each uncertain step is a new reasoning error. If it is not a new error, reply only: 'No error'; otherwise, provide a brief feedback for the step, including the error analysis and suggestion to correct."
    # )
    feedback_prompt = (
        "Question:\n" + question + "\n\n"
        "Reasoning:\n" + numbered_steps + "\n\n"
        f"Read uncertain steps {uncertain_steps_str} one by one, and check whether each uncertain step is a new reasoning error. "
        "If it is not a new error, reply only: 'No error'; otherwise, provide a brief feedback for the step, including the error analysis and suggestion to correct."
        "Terminate after you find an error."
    )
    step_analysis = api_inference(feedback_prompt, api_model)
    if verbose:
        print("<step_analysis>")
        print(step_analysis)
        print("</step_analysis>")

    reflect_prompt = (
        step_analysis + "\n\nBased on the feedback, revise your response."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
        {"role": "assistant", "content": numbered_steps},
        {"role": "user", "content": reflect_prompt}
    ]
    revised_response = _infer_model(messages)

    return revised_response






def judge_correctness(question, answer, output_text_list, api_model=API_MODEL):
    user_prompts = [
        "Are the two final results the same? Only focus on the final results and only answer Yes or No. Do not explain.\n"
        + question + "\n\n1. " + output_text + '\n\n2. ' + answer
        for output_text in output_text_list
    ]
    # use parallel_api_inference() from utils, return list of strs as response from gpt judger
    response_list = parallel_api_inference(user_prompts, api_model)
    return response_list

def judge_sc(question, output_text_list, correctness_bool_list, api_model=API_MODEL):
    '''
    return list of float as the self consistancy score of each output_text.

    Naive pairwise judging costs O(n^2) api calls and is not even transitive (a judge could call
    A~B and B~C but A!~C, corrupting the score). Instead, extract each response's final answer with
    one api call per response (O(n)), then send all n extracted answers to the judge in a single
    extra call that clusters them into equivalence groups -- transitivity is enforced by
    construction since every response gets exactly one group id. Total cost: n + 1 calls.

    correctness_bool_list (1-1 with output_text_list, from judge_correctness) lets us skip most of
    that cost: every response already judged correct necessarily agrees with the ground-truth answer,
    so they're all put in one group without any extraction/clustering calls. Only the responses
    judged incorrect need to be extracted and clustered among themselves (m <= n calls instead of n,
    plus at most one cluster call instead of always one). Total cost: m + (1 if m > 1 else 0) calls,
    where m = number of incorrect responses.
    '''
    n = len(output_text_list)
    if n <= 1:
        return [1.0] * n

    correct_ids = [i for i, is_correct in enumerate(correctness_bool_list) if is_correct]
    incorrect_ids = [i for i, is_correct in enumerate(correctness_bool_list) if not is_correct]

    group_id_of = {}
    next_group_id = 1
    if correct_ids:
        correct_group_id = next_group_id
        next_group_id += 1
        for i in correct_ids:
            group_id_of[i] = correct_group_id

    m = len(incorrect_ids)
    if m == 1:
        group_id_of[incorrect_ids[0]] = next_group_id
        next_group_id += 1
    elif m > 1:
        incorrect_output_text_list = [output_text_list[i] for i in incorrect_ids]
        extract_prompts = [
            "Extract only the final result/answer from the following response to the question below. "
            "Respond with the final result only, as concisely as possible (e.g. a number, expression, "
            "or short phrase). Do not explain.\n" + question + "\n\n" + output_text
            for output_text in incorrect_output_text_list
        ]
        final_answer_list = parallel_api_inference(extract_prompts, api_model)

        numbered_answers = "\n".join(
            f"{i + 1}. {final_answer}" for i, final_answer in enumerate(final_answer_list)
        )
        cluster_prompt = (
            f"Below is a numbered list of {m} final results/answers extracted from independent attempts "
            "at the same question. Group them by whether they represent the same final result, treating "
            "equivalent notations/forms (e.g. different units, simplified fractions, reordered lists) as "
            f"the same. Respond with exactly {m} lines, one per item in the same order, each line "
            "containing only a group id integer (use the same integer for items judged equivalent, "
            "starting from 1). Do not explain.\n\n" + numbered_answers
        )
        cluster_reply = api_inference(cluster_prompt, api_model)

        local_group_id_list = []
        for line in (cluster_reply.splitlines() if cluster_reply else []):
            digits = ''.join(ch for ch in line if ch.isdigit())
            if digits:
                local_group_id_list.append(int(digits))

        if len(local_group_id_list) != m:
            # cluster_reply was malformed/unparseable -- fall back to grouping by exact string match
            # of the extracted final answers, which needs no further api calls.
            local_group_id_list = []
            group_of_answer = {}
            for final_answer in final_answer_list:
                key = (final_answer or '').strip().lower()
                if key not in group_of_answer:
                    group_of_answer[key] = len(group_of_answer) + 1
                local_group_id_list.append(group_of_answer[key])

        # remap the judge's per-cluster-call-local group ids to ids unique across the whole n
        # responses (so they can't collide with correct_group_id or a prior cluster call's ids).
        local_to_global = {}
        for local_group_id in local_group_id_list:
            if local_group_id not in local_to_global:
                local_to_global[local_group_id] = next_group_id
                next_group_id += 1
        for i, local_group_id in zip(incorrect_ids, local_group_id_list):
            group_id_of[i] = local_to_global[local_group_id]

    group_counts = {}
    for i in range(n):
        group_counts[group_id_of[i]] = group_counts.get(group_id_of[i], 0) + 1

    return [group_counts[group_id_of[i]] / n for i in range(n)]


def judge_reasoning_correctness(question, answer, output_text_list, api_model=API_MODEL):
    user_prompts = []
    for output_text in output_text_list:
        user_prompt = (
            "Question:\n" + question + "\n\n"
            "Correct Answer:\n" + answer + "\n\n"
            "Reasoning:\n" + output_text + "\n\n"
            "Analyze the reasoning steps that attempt to solve this question, and decide whether the internal reasoning is correct. "
            "If the reasoning does not contain calculation or logical error, and does not contain confusion content, reply 'Yes'. "
            "If the reasoning contains mistakes (even if the mistake does not influence the final answer), or if it contains confusion, lacks clarity, reply 'No'. "
            "If you are not sure about your judgement, default to a decision of 'Yes'.\n"
            "After your analysis, reply with your reasoning, followed by the decision, either 'Yes' or 'No', on a separate line at the end."
        )
        user_prompts.append(user_prompt)
    judge_replies = parallel_api_inference(user_prompts, api_model)
    judge_bools = []
    for judge_reply in judge_replies:
        judge_bool_str = judge_reply.split('\n')[-1].strip().lower()
        if 'no' in judge_bool_str:
            judge_bools.append(False)
        else:
            judge_bools.append(True)
    return judge_replies, judge_bools



def judge_incorrect_step(question, answer, output_text, api_model=API_MODEL, verbose=False):
    
    step_str_list = step_split(output_text)
    if not step_str_list:
        return None, None, None
    numbered_steps = "\n".join(f"[step {i + 1}] {step_str}" for i, step_str in enumerate(step_str_list))

    final_answer_term = "Response (split into numbered steps):\n"
    
    user_prompt_1_llama = (
        "Question:\n" + question + "\n\n"
        "" + final_answer_term + numbered_steps + "\n\n"
        "Please provide your analysis for each step, about whether it contains specific calculation or logical mistake that leads to incorrect final result."
    )
    user_prompt_1_qwen = (
        "Question:\n" + question + "\n\n"
        "" + final_answer_term + numbered_steps + "\n\n"
        "Please provide your analysis for each step, about whether it contains specific calculation or logical mistake that leads to incorrect final result.\n"
        "When analyzing the current step, do not mention the issues belong to later steps"
    )
    user_prompt_1_mistral = (
        "Question:\n" + question + "\n\n"
        "" + final_answer_term + numbered_steps + "\n\n"
        "Please provide your analysis for each step, about whether it contains major mistake that leads to incorrect final result.\n"
        "When analyzing the current step, consider only that step and the preceding steps; "
        "do not take into account issues that arise only in subsequent steps. Do not overstate minor language or stylistic issues."
    )
    user_prompt_1 = user_prompt_1_llama
    if 'qwen' in args.model.lower():
        user_prompt_1 = user_prompt_1_qwen
    elif 'mistral' in args.model.lower():
        user_prompt_1 = user_prompt_1_mistral
    if verbose:
        print("[Prompt 1]", user_prompt_1)
    judge_reply_1 = api_inference(user_prompt_1, api_model)
    if verbose:
        print("[judge_reply 1]", judge_reply_1)

    user_prompt_2_llama = (
        "Question:\n" + question + "\n\n"
        "Response (split into numbered steps):\n" + numbered_steps + "\n\n"
        "Step by step analysis:\n" + judge_reply_1 + "\n\n"
        "According to the analysis, identify the step id of the first incorrect step.\n"
        "If the analysis points out multiple steps, "
        "do NOT mark procedural steps that only contain instruction for the next step, "
        "without actually performing calculation or logical deduction; "
        "do NOT mark steps that may be confusing, but are not containing specific calculation or logical mistakes;"
        "instead, choose the exact step that actually makes a calculation or logical mistake that leads to incorrect final result.\n"
        "Please first reason and then output your final answer in the format:\n"
        "WRONG_STEP: <integer>"
    )
    user_prompt_2_qwen = (
        "Question:\n" + question + "\n\n"
        "Response (split into numbered steps):\n" + numbered_steps + "\n\n"
        "Step by step analysis:\n" + judge_reply_1 + "\n\n"
        "According to the analysis, identify the step id of the first incorrect step.\n"
        "Please first give your reason and then output your final answer in a new line with the format:\n"
        "WRONG_STEP: <integer>"
    )
    user_prompt_2_mistral = (
        "Question:\n" + question + "\n\n"
        "Response (split into numbered steps):\n" + numbered_steps + "\n\n"
        "Step by step analysis:\n" + judge_reply_1 + "\n\n"
        "According to the analysis, identify the step id of the first step with a major mistake.\n"
        "Please first give your reason and then output your final answer in a new line with the format:\n"
        "WRONG_STEP: <integer>"
    )
    user_prompt_2 = user_prompt_2_llama
    if 'qwen' in args.model.lower():
        user_prompt_2 = user_prompt_2_qwen
    elif 'mistral' in args.model.lower():
        user_prompt_2 = user_prompt_2_mistral
    if verbose:
        print("[Prompt 2]", user_prompt_2)
    judge_reply = api_inference(user_prompt_2, api_model)
    if verbose:
        print("[judge_reply 2]", judge_reply)

    if judge_reply is None:
        return None, None, None

    last_line = judge_reply.strip().splitlines()[-1]
    digits = ''.join(ch for ch in last_line if ch.isdigit())
    if not digits:
        return None, None, None
    incorrect_step_id = int(digits) - 1
    if incorrect_step_id < 0 or incorrect_step_id >= len(step_str_list):
        return None, None, None

    incorrect_step_str = step_str_list[incorrect_step_id]
    return judge_reply_1 + '\n\n\n' + judge_reply, incorrect_step_id, incorrect_step_str








    


def step_token_id_starts(output_text, step_str_list):
    '''
    return step_token_id_start_list, a list of ints the same length as step_str_list: the index
    (into tokenizer.encode(output_text, add_special_tokens=False)) of the first token belonging to
    each step. step_str_list must be step_split(output_text) so that ''.join(step_str_list) ==
    output_text and the steps' char ranges are contiguous and in order.
    '''
    offsets = tokenizer(output_text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    n_tokens = len(offsets)
    step_token_id_start_list = []
    char_pos = 0
    token_idx = 0
    for step_str in step_str_list:
        while token_idx < n_tokens and offsets[token_idx][1] <= char_pos:
            token_idx += 1
        step_token_id_start_list.append(token_idx)
        char_pos += len(step_str)
    return step_token_id_start_list


# --- token-level uncertainty (UQ) metrics (compute_*_x / compute_uq_metrics), run on the HF `model`
# against an already-generated sequence gen_ids (prompt tokens `inputs` followed by the chosen
# rollout's generated continuation). ---

CCP_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "to", "of", "in", "on",
    "at", "by", "with", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "he", "she", "they", "we", "you", "i",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would", "should",
    "may", "might", "must", "not", "no", "yes", "than", "so", "such", "into", "about", "over",
    "under", "after", "before", "between", "also"
}
CCP_PUNCTUATION = set(string.punctuation)


def compute_neg_log_prob_x(records):
    '''Token-level negative log-probability of the generated token.'''
    return '- log_prob', 0.0, -records['log_prob'].to_numpy()


def compute_entropy_x(records):
    '''Token-level predictive entropy at the position generating each token.'''
    return 'entropy', 0.0, records['entropy'].to_numpy()


def compute_prob_margin_x(gen_ids, inputs, probs):
    '''Token-level margin between the selected token's probability and its top competitor.'''
    gen_start = inputs.shape[-1]
    gen_end = gen_ids.shape[1]
    out_token_ids = gen_ids[0, gen_start:gen_end]
    out_pos = torch.arange(gen_start, gen_end, device=gen_ids.device) - 1
    out_probs = probs[out_pos]

    selected_probs = out_probs.gather(1, out_token_ids.unsqueeze(1)).squeeze(1)
    top2_probs, top2_ids = torch.topk(out_probs, k=2, dim=-1)
    competitor_probs = torch.where(
        top2_ids[:, 0].eq(out_token_ids),
        top2_probs[:, 1],
        top2_probs[:, 0],
    )
    prob_margin = 1.0 - (selected_probs - competitor_probs)
    return 'prob_margin', 0.0, prob_margin.detach().float().cpu().numpy()


def compute_log_rand_pert_x(model, gen_ids, inputs, gen_probs, records, topk_tokens, n_pert=20, sigma=args.rand_pert_sigma):
    '''
    Perturb the input embeddings with Gaussian noise n_pert times and use the resulting spread of
    per-token log-probabilities as an uncertainty score. Also returns the topk tokens/probs whose
    probability increases the most under perturbation, used later to seed forked rollouts.

    Perturbations are applied and forwarded through the model one at a time (rather than stacked
    into a single batch of n_pert) so peak memory stays bounded by one perturbation's logits instead
    of scaling with n_pert -- batching all n_pert full-sequence, full-vocab logits at once was
    causing CUDA OOMs on long responses.
    '''
    t0 = time.perf_counter()
    gen_start = inputs.shape[-1]
    gen_end = gen_ids.shape[1]
    out_pos = torch.arange(gen_start, gen_end, device=gen_ids.device) - 1
    out_token_ids = gen_ids[0, gen_start:gen_end]

    with torch.no_grad():
        embeds = model.get_input_embeddings()(gen_ids)  # (1, seq, hidden)

        pert_probs_sum = torch.zeros_like(gen_probs)
        for k in range(n_pert):
            noise = torch.randn(embeds.shape, device=embeds.device, dtype=embeds.dtype) * sigma
            noisy_embeds = embeds + noise  # (1, seq, hidden)

            outputs2 = model(inputs_embeds=noisy_embeds)
            log_probs2 = torch.log_softmax(outputs2.logits[0, out_pos, :], dim=-1)  # (num_out, vocab)

            selected_log_probs_k = log_probs2.gather(-1, out_token_ids.unsqueeze(1)).squeeze(1).double()
            records['prob_' + str(k + 1)] = selected_log_probs_k.cpu().numpy()

            pert_probs_sum += torch.exp(log_probs2).to(gen_probs.dtype)

        xi = np.var(records.drop(columns=["token", "prob", "log_prob", "entropy"]).to_numpy(), axis=1)
    elapsed = time.perf_counter() - t0

    pert_probs_avg = pert_probs_sum / n_pert
    prob_increase = pert_probs_avg - gen_probs
    _, topk_ids = prob_increase.topk(topk_tokens, dim=-1)
    topk_probs_pert = gen_probs.gather(1, topk_ids)
    fork_info = {
        'top_k_tokens': [row.tolist() for row in topk_ids],
        'top_k_probs': topk_probs_pert.tolist(),
    }
    return 'log_rand_pert', elapsed, xi, fork_info


def compute_input_embeds_grad(model, gen_ids, inputs):
    '''
    Shared dependency for l_inf_pert, l_2_pert, grad_norm_l1 and grad_norm_l2: the gradient of the
    summed generated-token log-probability w.r.t. the input embeddings.
    '''
    t0 = time.perf_counter()
    embeds = model.get_input_embeddings()(gen_ids)
    outputs2 = model(inputs_embeds=embeds)
    probs2 = torch.log_softmax(outputs2.logits, dim=-1)[0]
    g_list = []
    for i, token_id in enumerate(gen_ids[0]):
        if i < inputs.shape[-1]:
            continue
        g_list.append(probs2[i-1, token_id])
    J = torch.sum(torch.stack(g_list))
    grad_embeds, = torch.autograd.grad(J, embeds)
    elapsed = time.perf_counter() - t0
    return embeds, grad_embeds, elapsed


def compute_l_inf_pert_x(model, gen_ids, inputs, gen_probs, records, embeds, grad_embeds, grad_embeds_time, topk_tokens, epsilon=args.adv_pert_epsilon):
    '''Adversarial-style L-inf (sign of gradient) perturbation of the input embeddings.'''
    t0 = time.perf_counter()
    clipped_grad = torch.sign(grad_embeds) * epsilon
    with torch.no_grad():
        noisy_embeds = embeds - clipped_grad
        outputs2 = model(inputs_embeds=noisy_embeds)
        probs2 = torch.log_softmax(outputs2.logits, dim=-1)[0]
        new_probs = []
        for i, token_id in enumerate(gen_ids[0]):
            if i < inputs.shape[-1]:
                continue
            new_probs.append(round(probs2[i-1, token_id].item(), 4))
        records['prob_sign_pert'] = new_probs
    xi = records['log_prob'].to_numpy() - records['prob_sign_pert'].to_numpy()
    elapsed = grad_embeds_time + time.perf_counter() - t0

    gen_start = inputs.shape[-1]
    pert_probs = torch.exp(probs2[gen_start - 1:-1])
    prob_increase = pert_probs - gen_probs
    _, topk_ids = prob_increase.topk(topk_tokens, dim=-1)
    topk_probs_pert = gen_probs.gather(1, topk_ids)
    fork_info = {
        'top_k_tokens': [row.tolist() for row in topk_ids],
        'top_k_probs': topk_probs_pert.tolist(),
    }
    return 'l_inf_pert', elapsed, xi, fork_info


def compute_l_2_pert_x(model, gen_ids, inputs, gen_probs, records, embeds, grad_embeds, grad_embeds_time, topk_tokens, epsilon=args.adv_pert_epsilon):
    '''Adversarial-style L2 (raw gradient) perturbation of the input embeddings.'''
    t0 = time.perf_counter()
    clipped_grad = grad_embeds * epsilon
    with torch.no_grad():
        noisy_embeds = embeds - clipped_grad
        outputs2 = model(inputs_embeds=noisy_embeds)
        probs2 = torch.log_softmax(outputs2.logits, dim=-1)[0]
        new_probs = []
        for i, token_id in enumerate(gen_ids[0]):
            if i < inputs.shape[-1]:
                continue
            new_probs.append(round(probs2[i-1, token_id].item(), 4))
        records['prob_pert'] = new_probs
    xi = records['log_prob'].to_numpy() - records['prob_pert'].to_numpy()
    elapsed = grad_embeds_time + time.perf_counter() - t0

    gen_start = inputs.shape[-1]
    pert_probs = torch.exp(probs2[gen_start - 1:-1])
    prob_increase = pert_probs - gen_probs
    _, topk_ids = prob_increase.topk(topk_tokens, dim=-1)
    topk_probs_pert = gen_probs.gather(1, topk_ids)
    fork_info = {
        'top_k_tokens': [row.tolist() for row in topk_ids],
        'top_k_probs': topk_probs_pert.tolist(),
    }
    return 'l_2_pert', elapsed, xi, fork_info


def compute_grad_norm_l1_x(grad_embeds, grad_embeds_time, inputs, gen_ids):
    '''L1 norm of the input-embedding gradient at each generated position, as an uncertainty score.'''
    t0 = time.perf_counter()
    grad_norm_l1 = torch.linalg.vector_norm(grad_embeds[0], ord=1, dim=-1)
    xi = grad_norm_l1[inputs.shape[-1]:gen_ids.shape[1]].detach().float().cpu().numpy()
    elapsed = grad_embeds_time + time.perf_counter() - t0
    return 'grad_norm_l1', elapsed, xi


def compute_grad_norm_l2_x(grad_embeds, grad_embeds_time, inputs, gen_ids):
    '''L2 norm of the input-embedding gradient at each generated position, as an uncertainty score.'''
    t0 = time.perf_counter()
    grad_norm_l2 = torch.linalg.vector_norm(grad_embeds[0], ord=2, dim=-1)
    xi = grad_norm_l2[inputs.shape[-1]:gen_ids.shape[1]].detach().float().cpu().numpy()
    elapsed = grad_embeds_time + time.perf_counter() - t0
    return 'grad_norm_l2', elapsed, xi


def compute_ccp_x(tokenizer, gen_ids, inputs, probs, stop_words=CCP_STOP_WORDS, punctuation_set=CCP_PUNCTUATION):
    '''
    'CCP' CCP_word(x_j) score as token-level uncertainty score.
    Lightweight token-level approximation:
    CCP_word = P(meaning | claim_type, prefix) ~= sum_{entail} p / sum_{same claim type} p
    converted to uncertainty with (1 - CCP_word).
    '''
    t0 = time.perf_counter()
    ccp_scores = []
    for i, token_id in enumerate(gen_ids[0]):
        if i < inputs.shape[-1]:
            continue

        token_str = tokenizer.decode(token_id)
        base = token_str.strip().lower()

        # Functional words are treated as fully confident in CCP (paper setting).
        if (base == "") or (base in stop_words) or all(ch in punctuation_set for ch in base):
            ccp_scores.append(0.0)  # uncertainty = 1 - 1
            continue

        has_digit = any(ch.isdigit() for ch in base)
        if has_digit and all(ch.isdigit() or ch in ".,:+-/%" for ch in base):
            base_type = "number"
        elif base.isalpha():
            base_type = "word"
        elif has_digit:
            base_type = "alnum"
        elif all(ch in punctuation_set for ch in base):
            base_type = "punct"
        else:
            base_type = "other"

        prob_row = probs[i-1]
        topk = min(10, prob_row.shape[-1])
        topk_probs, topk_ids = torch.topk(prob_row, k=topk)
        cand_prob = {int(cid.item()): float(cp.item()) for cid, cp in zip(topk_ids, topk_probs)}
        base_tid = int(token_id.item())
        cand_prob[base_tid] = float(prob_row[token_id].item())  # ensure generated token is present

        num_e = 0.0
        den_ct = 0.0
        for cand_id, p_cand in cand_prob.items():
            cand_str = tokenizer.decode([cand_id])
            cand = cand_str.strip().lower()
            if cand == "":
                cand_type = "blank"
            else:
                cand_has_digit = any(ch.isdigit() for ch in cand)
                if cand_has_digit and all(ch.isdigit() or ch in ".,:+-/%" for ch in cand):
                    cand_type = "number"
                elif cand.isalpha():
                    cand_type = "word"
                elif cand_has_digit:
                    cand_type = "alnum"
                elif all(ch in punctuation_set for ch in cand):
                    cand_type = "punct"
                else:
                    cand_type = "other"

            same_claim_type = cand_type == base_type
            if not same_claim_type:
                continue
            den_ct += p_cand

            if base_type == "number":
                entail_like = cand == base
            elif base_type == "word":
                sim = textdistance.levenshtein.normalized_similarity(base, cand) if (base and cand) else 0.0
                entail_like = (sim >= 0.8) or (cand == base)
            else:
                sim = textdistance.levenshtein.normalized_similarity(base, cand) if (base and cand) else 0.0
                entail_like = (sim >= 0.9) or (cand == base)

            if entail_like:
                num_e += p_cand

        ccp_word = num_e / (den_ct + 1e-12)
        ccp_scores.append(1.0 - float(np.clip(ccp_word, 0.0, 1.0)))

    elapsed = time.perf_counter() - t0
    return 'CCP', elapsed, np.array(ccp_scores)


def compute_tokensar_x(question, records):
    '''
    'TokenSAR' TokenSAR(s_j, x) score as token-level uncertainty score.
    ET(z_i)= -log p(z_i|prefix,x) * R_tilde(z_i), with R_tilde normalized relevance.
    Relevance is approximated with a semantic-change proxy via text similarity before/after token removal.
    '''
    t0 = time.perf_counter()
    gen_token_texts = records["token"].tolist()
    full_sentence = ''.join(gen_token_texts)
    full_with_prompt = question + "\n" + full_sentence
    relevance = []
    for ti in range(len(gen_token_texts)):
        sent_wo_ti = ''.join(gen_token_texts[:ti] + gen_token_texts[ti+1:])
        sent_wo_ti_with_prompt = question + "\n" + sent_wo_ti
        sim = textdistance.cosine.normalized_similarity(full_with_prompt, sent_wo_ti_with_prompt)
        relevance.append(1.0 - abs(float(sim)))
    relevance = np.array(relevance, dtype=np.float64)
    relevance = relevance / (np.sum(relevance) + 1e-12)
    token_sar = (-records["log_prob"].to_numpy()) * relevance
    elapsed = time.perf_counter() - t0
    return 'TokenSAR', elapsed, token_sar


def compute_tokur_perturbed_stats(model, gen_ids, inputs, perturb_state, num_perturb):
    '''
    Shared dependency for tokur_tu, tokur_au and tokur_eu: repeatedly applies a low-rank random
    perturbation to the q_proj/k_proj weights (TokUR), forwards the (unperturbed) generated
    sequence through the perturbed model, and accumulates the per-token mean predictive
    distribution (for TU) and mean predictive entropy (for AU) across perturbations.
    '''
    t0 = time.perf_counter()
    gen_start = inputs.shape[-1]
    gen_end = gen_ids.shape[1]
    out_pos = torch.arange(gen_start, gen_end, device=gen_ids.device) - 1
    num_out = out_pos.shape[0]
    vocab_size = int(getattr(model.config, "vocab_size", None) or model.get_output_embeddings().out_features)

    mean_probs = torch.zeros((num_out, vocab_size), dtype=torch.float32, device="cpu")
    au_entropy_sum = torch.zeros(num_out, dtype=torch.float64, device="cpu")

    with torch.no_grad():
        for _ in range(num_perturb):
            sampled_eps = _apply_low_rank_perturbation(perturb_state)
            try:
                outputs_p = model(gen_ids)
                logits_p = outputs_p.logits[0]
                log_probs_p = torch.log_softmax(logits_p[out_pos], dim=-1).float()
                probs_p = torch.exp(log_probs_p)

                mean_probs += probs_p.cpu()
                au_entropy_sum += (-(probs_p * log_probs_p).sum(dim=-1)).cpu().double()
            finally:
                _remove_low_rank_perturbation(perturb_state, sampled_eps)

    mean_probs = mean_probs / float(num_perturb)
    au_entropy = (au_entropy_sum / float(num_perturb)).float()
    elapsed = time.perf_counter() - t0
    return mean_probs, au_entropy, elapsed


def compute_tokur_tu_x(mean_probs, base_elapsed, eps_floor=1e-12):
    '''TokUR total uncertainty: entropy of the perturbation-averaged predictive distribution.'''
    t0 = time.perf_counter()
    tu = -(mean_probs * torch.log(mean_probs.clamp_min(eps_floor))).sum(dim=-1)
    elapsed = base_elapsed + time.perf_counter() - t0
    return 'tokur_tu', elapsed, tu.numpy()


def compute_tokur_au_x(au_entropy, base_elapsed):
    '''TokUR aleatoric uncertainty: perturbation-averaged predictive entropy.'''
    t0 = time.perf_counter()
    au = au_entropy.numpy()
    elapsed = base_elapsed + time.perf_counter() - t0
    return 'tokur_au', elapsed, au


def compute_tokur_eu_x(tokur_tu_xi, tokur_au_xi, base_elapsed):
    '''TokUR epistemic uncertainty: total uncertainty minus aleatoric uncertainty.'''
    t0 = time.perf_counter()
    eu = np.asarray(tokur_tu_xi) - np.asarray(tokur_au_xi)
    elapsed = base_elapsed + time.perf_counter() - t0
    return 'tokur_eu', elapsed, eu


# The perturbation-based x methods (log_rand_pert, l_inf_pert, l_2_pert) also return a fork_info
# dict of top-k tokens/probs meant to seed forked rollouts; this script has no forking step, so
# that return value is requested with the smallest valid k and discarded below.
_UNUSED_FORK_TOPK = 1

TOP_CANDIDATES_K = 5


def compute_topk_candidates(tokenizer, gen_probs, k=TOP_CANDIDATES_K):
    '''
    For each generated position, the top-k candidate tokens (by predicted probability) and their
    probabilities -- rank 1 is the most likely candidate at that position (not necessarily the
    token that was actually generated).

    return: dict with "top{rank}_tokens" (list of str, one per generated position) and
    "top{rank}_probs" (list of float) for rank in 1..k.
    '''
    topk_probs, topk_ids = gen_probs.topk(k, dim=-1)  # (num_out, k)
    topk_probs = topk_probs.detach().float().cpu()
    topk_ids = topk_ids.detach().cpu()

    topk_info = {}
    for rank in range(1, k + 1):
        rank_ids = topk_ids[:, rank - 1]
        rank_probs = topk_probs[:, rank - 1]
        topk_info[f"top{rank}_tokens"] = [tokenizer.decode(tid) for tid in rank_ids]
        topk_info[f"top{rank}_probs"] = rank_probs.tolist()
    return topk_info


GBU_EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _gbu_sent_embed(sentences):
    '''Mean-pooled, L2-normalized sentence embeddings.'''
    if not hasattr(_gbu_sent_embed, "_tokenizer"):
        _gbu_sent_embed._tokenizer = AutoTokenizer.from_pretrained(GBU_EMB_MODEL_NAME)
        _gbu_sent_embed._model = AutoModel.from_pretrained(GBU_EMB_MODEL_NAME, device_map="auto")
    emb_tokenizer = _gbu_sent_embed._tokenizer
    emb_model = _gbu_sent_embed._model

    enc = emb_tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(emb_model.device)
    attention_mask = enc["attention_mask"].to(emb_model.device)
    with torch.no_grad():
        out = emb_model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        mean_pooled = summed / counts
        emb = nn.functional.normalize(mean_pooled, p=2, dim=1)
    return emb.cpu().numpy()


def _gbu_graph_closeness(graph_neighbor_list, start_node):
    '''
    Normalized closeness centrality of start_node in the cluster<->response bipartite graph,
    referred to https://arxiv.org/abs/2410.20783.
    '''
    distance = {start_node: 0}
    queue = [start_node]
    while queue:
        current_node = queue.pop(0)
        for next_node in graph_neighbor_list[current_node]:
            if next_node not in distance:
                distance[next_node] = distance[current_node] + 1
                queue.append(next_node)
    total_nodes = len(graph_neighbor_list)
    return (total_nodes - 1) / sum(distance.values()) * total_nodes / len(distance)


def compute_gbu_x(output_text_list, choosen_response_id, num_gen_tokens):
    '''
    'GBU' graph based uncertainty score. Derived from self-consistency, but -- unlike judge_sc's
    whole-response score -- identifies step-level (in)consistency, following
    https://arxiv.org/abs/2410.20783: every rollout response in output_text_list
    is split into steps with step_split, each step
    is embedded and clustered across all responses, and a bipartite cluster<->response graph is
    built from cluster membership. Each step of the chosen response is then scored by the inverse
    closeness centrality of its cluster in that graph -- a step whose cluster sits close to every
    rollout's response node recurs across rollouts (consistent, low score); a step whose cluster is
    far from most response nodes appears in few rollouts (inconsistent, high score). Step scores
    are broadcast to every token position inside that step (via step_token_id_starts) to produce a
    token-level x score.
    '''
    t0 = time.perf_counter()

    responses_step_lists = [step_split(output_text) for output_text in output_text_list]

    sentences_list = []
    response_sentence_ids = [[] for _ in output_text_list]
    for response_id, step_list in enumerate(responses_step_lists):
        for step_str in step_list:
            response_sentence_ids[response_id].append(len(sentences_list))
            sentences_list.append(step_str)

    n_sentences = len(sentences_list)
    if n_sentences == 0:
        elapsed = time.perf_counter() - t0
        return 'gbu', elapsed, np.zeros(num_gen_tokens)

    embeddings = _gbu_sent_embed(sentences_list)
    n_clusters = max(1, min(n_sentences, n_sentences // 5))
    labels = KMeans(n_clusters=n_clusters, n_init=10).fit_predict(embeddings)

    num_responses = len(output_text_list)
    graph_neighbor_list = [set() for _ in range(n_clusters + num_responses)]
    for response_id, sentence_ids in enumerate(response_sentence_ids):
        response_node = n_clusters + response_id
        for sentence_id in sentence_ids:
            cluster_node = int(labels[sentence_id])
            graph_neighbor_list[cluster_node].add(response_node)
            graph_neighbor_list[response_node].add(cluster_node)

    cluster_score_cache = {}
    def cluster_uncertainty(cluster_node):
        if cluster_node not in cluster_score_cache:
            cluster_score_cache[cluster_node] = 1.0 / _gbu_graph_closeness(graph_neighbor_list, cluster_node)
        return cluster_score_cache[cluster_node]

    chosen_output_text = output_text_list[choosen_response_id]
    chosen_step_list = responses_step_lists[choosen_response_id]
    step_token_id_start_list = step_token_id_starts(chosen_output_text, chosen_step_list)

    xi = np.zeros(num_gen_tokens)
    for i, sentence_id in enumerate(response_sentence_ids[choosen_response_id]):
        cluster_node = int(labels[sentence_id])
        token_start = step_token_id_start_list[i]
        token_end = step_token_id_start_list[i + 1] if i + 1 < len(step_token_id_start_list) else num_gen_tokens
        xi[token_start:token_end] = cluster_uncertainty(cluster_node)

    elapsed = time.perf_counter() - t0
    return 'gbu', elapsed, xi


def compute_uq_metrics(question, gen_ids, inputs, output_text_list, choosen_response_id):
    '''
    Run every UQ x method (token-level uncertainty score) against one already-generated sequence
    gen_ids (prompt tokens inputs followed by the generated continuation). output_text_list (all
    sampled rollouts for this question) and choosen_response_id (index into output_text_list of the
    rollout gen_ids' continuation was built from) are needed by compute_gbu_x, which scores the
    chosen response's consistency against the other rollouts.

    return: x_names (list of str), x_times (list of float), x_list (list of np.ndarray, 1-1 with
    x_names), records (pd.DataFrame with a "token" column, one row per generated token, 1-1 with
    each xi in x_list), and topk_info (dict of "top{rank}_tokens"/"top{rank}_probs" per generated
    position, see compute_topk_candidates).
    '''
    with torch.no_grad():
        outputs = model(gen_ids)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0]
        log_probs = torch.log_softmax(logits, dim=-1)[0]
        entropy = -(probs * log_probs).sum(dim=-1)

    gen_start = inputs.shape[-1]
    gen_probs = probs[gen_start - 1:-1]  # probs predicting each generated token

    records = []
    for i, token_id in enumerate(gen_ids[0]):
        if i < inputs.shape[-1]:
            continue
        token_str = tokenizer.decode(token_id)
        p1 = probs[i-1, token_id].item()
        lp1 = log_probs[i-1, token_id].item()
        e = entropy[i-1].item()
        records.append({"token": token_str, "prob": p1, "log_prob": lp1, "entropy": e})  # the token i matches the output of i-1
    records = pd.DataFrame(records)

    x_names = []
    x_times = []
    x_list = []

    name, elapsed, xi = compute_neg_log_prob_x(records)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_entropy_x(records)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_prob_margin_x(gen_ids, inputs, probs)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi, _ = compute_log_rand_pert_x(model, gen_ids, inputs, gen_probs, records, _UNUSED_FORK_TOPK)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    embeds, grad_embeds, grad_embeds_time = compute_input_embeds_grad(model, gen_ids, inputs)

    name, elapsed, xi, _ = compute_l_inf_pert_x(model, gen_ids, inputs, gen_probs, records, embeds, grad_embeds, grad_embeds_time, _UNUSED_FORK_TOPK)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi, _ = compute_l_2_pert_x(model, gen_ids, inputs, gen_probs, records, embeds, grad_embeds, grad_embeds_time, _UNUSED_FORK_TOPK)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_grad_norm_l1_x(grad_embeds, grad_embeds_time, inputs, gen_ids)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_grad_norm_l2_x(grad_embeds, grad_embeds_time, inputs, gen_ids)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_ccp_x(tokenizer, gen_ids, inputs, probs)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_tokensar_x(question, records)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    mean_probs, au_entropy, tokur_stats_time = compute_tokur_perturbed_stats(model, gen_ids, inputs, tokur_perturb_state, tokur_cfg["num_perturb"])

    name, elapsed, tokur_tu_xi = compute_tokur_tu_x(mean_probs, tokur_stats_time)
    x_names.append(name); x_times.append(elapsed); x_list.append(tokur_tu_xi)

    name, elapsed, tokur_au_xi = compute_tokur_au_x(au_entropy, tokur_stats_time)
    x_names.append(name); x_times.append(elapsed); x_list.append(tokur_au_xi)

    name, elapsed, xi = compute_tokur_eu_x(tokur_tu_xi, tokur_au_xi, tokur_stats_time)
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    name, elapsed, xi = compute_gbu_x(output_text_list, choosen_response_id, len(records))
    x_names.append(name); x_times.append(elapsed); x_list.append(xi)

    topk_info = compute_topk_candidates(tokenizer, gen_probs)

    return x_names, x_times, x_list, records, topk_info








if os.path.exists(save_filename + '.json'):
    record_json = json.load(open(save_filename + '.json', 'r'))
else:
    record_json = {"args": vars(args), "data": []}
for idx in range(len(ds)):
    if idx in [record_json_dict_exist['idx'] for record_json_dict_exist in record_json['data']]:
        continue
    record_json_dict = {"idx": idx}

    if args.ds == 'math':
        question = ds[idx]["problem"]
        answer = ds[idx]['solution']
    elif args.ds == 'gsm8k':
        question = ds[idx]["question"]
        answer = ds[idx]['answer']
    elif args.ds == 'bbh':
        if args.subset == 2:
            question = "Here is a standard 'liars/truthtellers' puzzle.\n" + ds[idx]["input"] + "\nPlease explain step by step before giving your judgement."
            answer = ds[idx]["target"]
        else:
            question = ds[idx]["input"] + "\nPlease explain step by step before giving your judgement."
            answer = ds[idx]["target"]

    if '[asy]' in question: # ignore any questions with figures
        print('Ignoring question with figures')
        continue

    print('............................')
    print('question id: ', idx)
    messages = [{"role": "system", "content": system_prompt},{"role": "user", "content": question},]
    record_json_dict["question"] = question
    record_json_dict["answer"] = answer
    record_json_dict["messages"] = messages

    prompt_ids, output_text_list, output_token_ids_list, output_text_finished_list = sample_rollouts(messages, args.sc_rollout, args.T, args.seed)
    record_json_dict["output_text_list"] = output_text_list
    record_json_dict["output_text_finished_list"] = output_text_finished_list

    correctness_judge_reply_list = judge_correctness(question, answer, output_text_list)
    correctness_bool_list = [reply is not None and 'no' not in reply.lower() for reply in correctness_judge_reply_list]
    record_json_dict["correctness_judge_reply_list"] = correctness_judge_reply_list
    record_json_dict["correctness_bool_list"] = correctness_bool_list
    

    judge_reasoning_correctness_output_text_list = [output_text_list[rollout_i] for rollout_i in range(len(output_text_list)) if correctness_bool_list[rollout_i]]
    judge_reasoning_correctness_replies, judge_reasoning_correctness_bools = judge_reasoning_correctness(question, answer, judge_reasoning_correctness_output_text_list)
    reasoning_correctness_judge_reply_list = []
    reasoning_correctness_bool_list = []
    for correctness_bool in correctness_bool_list:
        if correctness_bool:
            reasoning_correctness_judge_reply_list.append(judge_reasoning_correctness_replies.pop(0))
            reasoning_correctness_bool_list.append(judge_reasoning_correctness_bools.pop(0))
        else:
            reasoning_correctness_judge_reply_list.append('')
            reasoning_correctness_bool_list.append(False)
    record_json_dict["reasoning_correctness_judge_reply_list"] = reasoning_correctness_judge_reply_list
    record_json_dict["reasoning_correctness_bool_list"] = reasoning_correctness_bool_list

    sc_score_list = judge_sc(question, output_text_list, correctness_bool_list)
    record_json_dict["sc_score_list"] = sc_score_list
    

    print("PRINT SC")
    print(f"[Question]: {question}")
    print(f"[Answer]: {answer}")
    for idx, (output_text, correctness_judge_reply, reasoning_correctness_bool, sc_score) in enumerate(zip(output_text_list, correctness_judge_reply_list, reasoning_correctness_bool_list, sc_score_list)):
        print('\n\n')
        print(f"[Output {idx}]: {output_text}")
        print(f"[Correctness Judge Reply {idx}]: {correctness_judge_reply}")
        print(f"[Intermediate Correctness]: {reasoning_correctness_bool}")
        print(f"[SC Score {idx}]: {sc_score}")

    choosen_response_id_candidates = [i for i in range(len(output_text_list)) if record_json_dict["output_text_finished_list"][i]]
    if not choosen_response_id_candidates:
        choosen_response_id_candidates = list(range(len(output_text_list)))
    choosen_response_id = max(choosen_response_id_candidates, key=lambda i: sc_score_list[i])
    record_json_dict['choosen_response_id'] = choosen_response_id

    output_text = output_text_list[choosen_response_id]
    step_str_list = step_split(output_text)
    record_json_dict['step_str_list'] = step_str_list
    step_token_id_start_list = step_token_id_starts(output_text, step_str_list)
    record_json_dict['step_token_id_start_list'] = step_token_id_start_list
    # if not record_json_dict["reasoning_correctness_bool_list"][record_json_dict['choosen_response_id']]:
    #     judge_reply, incorrect_step_id, incorrect_step_str = judge_incorrect_step(question, answer, output_text)
    #     if incorrect_step_str is None:
    #         print('Could not locate an incorrect step, skip.')
    #         continue
    #     record_json_dict['judge_reply'] = judge_reply
    #     record_json_dict['incorrect_step_id'] = incorrect_step_id
    #     record_json_dict['incorrect_step_str'] = incorrect_step_str

    # print("PRINT INCORRECT STEP")
    # print(f"[Question]: {question}")
    # print(f"[Answer]: {answer}")
    # print(f"[Output Text sc={sc_score_list[choosen_response_id]}]: {output_text}")
    # print("[Steps]: ")
    # for step_str in step_split(output_text):
    #     print(f"<{step_str}>")
    # if 'judge_reply' in record_json_dict:
    #     print(f"[Judge Reply]: {record_json_dict['judge_reply']}")
    #     print(f"[Incorrect Step]: {record_json_dict['incorrect_step_str']}")
    #     token_id_list = tokenizer.encode(output_text, add_special_tokens=False)
    #     tokens = [tokenizer.decode([token_id]) for token_id in token_id_list]
    #     incorrect_step_token_id_start = step_token_id_start_list[record_json_dict['incorrect_step_id']]
    #     incorrect_step_token_id_end = (
    #         step_token_id_start_list[record_json_dict['incorrect_step_id'] + 1]
    #         if record_json_dict['incorrect_step_id'] + 1 < len(step_token_id_start_list)
    #         else len(token_id_list)
    #     )
    #     incorrect_step_str_id_match = ''.join(tokens[incorrect_step_token_id_start:incorrect_step_token_id_end])
    #     print(f"[Incorrect Step match by token id]: {incorrect_step_str_id_match}")



    inputs = torch.tensor([prompt_ids], device=model.device)
    gen_ids = torch.tensor([prompt_ids + output_token_ids_list[choosen_response_id]], device=model.device)
    x_names, x_times, x_list, records, topk_info = compute_uq_metrics(question, gen_ids, inputs, output_text_list, choosen_response_id)
    record_json_dict["x_names"] = x_names
    record_json_dict["x_times"] = x_times
    record_json_dict["tokens"] = records['token'].tolist()
    record_json_dict["x"] = [xi.tolist() for xi in x_list]
    record_json_dict.update(topk_info)

    
    # print("PRINT TOKEN LEVEL SCORES")
    # print_token_str_list = []
    # for i, (token_str, nll_score, entropy_score, rand_pert_score, adv_pert_score) in enumerate(zip(record_json_dict['tokens'], record_json_dict['x'][0], record_json_dict['x'][1], record_json_dict['x'][3], record_json_dict['x'][4])):
    #     nll_score_rank = str(len([v for v in record_json_dict['x'][0] if v > nll_score]))
    #     entropy_score_rank = str(len([v for v in record_json_dict['x'][1] if v > entropy_score]))
    #     rand_pert_score_rank = str(len([v for v in record_json_dict['x'][3] if v > rand_pert_score]))
    #     adv_pert_score_rank = str(len([v for v in record_json_dict['x'][4] if v > adv_pert_score]))
    #     nll_score_rank += ' ' * (3 - len(nll_score_rank))
    #     entropy_score_rank += ' ' * (3 - len(entropy_score_rank))
    #     rand_pert_score_rank += ' ' * (3 - len(rand_pert_score_rank))
    #     adv_pert_score_rank += ' ' * (3 - len(adv_pert_score_rank))
    #     print_token_str = f"[{i}] {repr(token_str)}{' ' * max(2, (12 - len(repr(token_str))))}{nll_score:.4f}[{nll_score_rank}] {entropy_score:.4f}[{entropy_score_rank}] {rand_pert_score:.4f}[{rand_pert_score_rank}] {adv_pert_score:.4f}[{adv_pert_score_rank}]"
    #     # print_token_str += ' ' * max(2, (72 - len(print_token_str)))
    #     # for rank in [1,2,3,4,5]:
    #     #     topk_token_str = repr(record_json_dict[f"top{rank}_tokens"][i])
    #     #     topk_token_prob = record_json_dict[f"top{rank}_probs"][i]
    #     #     candidate_str = f"{topk_token_str}{' ' * max(2, (12 - len(topk_token_str)))}[{topk_token_prob:.4f}]"
    #     #     print_token_str += candidate_str + ' ' * max(2, (24 - len(candidate_str)))
    #     print_token_str_list.append(print_token_str)
    # for print_token_str in print_token_str_list:
    #     print(print_token_str)


    if max(sc_score_list) <= args.sc_threshold:
        record_json_dict['reflect'] = {}

        # reflect_response = model_reflect(question, step_str_list, [])
        # record_json_dict['reflect']['reflect_response'] = reflect_response
        # reflect_correctness_judge_reply = judge_correctness(question, answer, [reflect_response])[0]
        # reflect_correctness_bool = reflect_correctness_judge_reply is not None and 'no' not in reflect_correctness_judge_reply.lower()
        # record_json_dict['reflect']["reflect_correctness_judge_reply"] = reflect_correctness_judge_reply
        # record_json_dict['reflect']["reflect_correctness_bool"] = reflect_correctness_bool

        for x_name, aggregation_method in method_name_func_list:
            x_name_method_str = f"{x_name} {aggregation_method.__name__}"
            record_json_dict['reflect'][x_name_method_str] = {}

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
            ranked_step_ids = sorted(list(range(len(x_step_list))), key=lambda i: x_step_list[i], reverse=True)
            top5_step_ids = ranked_step_ids[:5]
            top10p_step_ids = ranked_step_ids[:max(1, round(0.1 * len(ranked_step_ids)))]
            top20p_step_ids = ranked_step_ids[:max(1, round(0.2 * len(ranked_step_ids)))]
            record_json_dict['reflect'][x_name_method_str]['top5_step_ids'] = top5_step_ids
            record_json_dict['reflect'][x_name_method_str]['top10p_step_ids'] = top10p_step_ids
            record_json_dict['reflect'][x_name_method_str]['top20p_step_ids'] = top20p_step_ids


            top10p_reflect_response = model_gtfeedback_reflect(question, step_str_list, top10p_step_ids)
            record_json_dict['reflect'][x_name_method_str]['top10p_reflect_response'] = top10p_reflect_response
            top10p_reflect_correctness_judge_reply = judge_correctness(question, answer, [top10p_reflect_response])[0]
            top10p_reflect_correctness_bool = top10p_reflect_correctness_judge_reply is not None and 'no' not in top10p_reflect_correctness_judge_reply.lower()
            record_json_dict['reflect'][x_name_method_str]["top10p_reflect_correctness_judge_reply"] = top10p_reflect_correctness_judge_reply
            record_json_dict['reflect'][x_name_method_str]["top10p_reflect_correctness_bool"] = top10p_reflect_correctness_bool

            top20p_reflect_response = model_gtfeedback_reflect(question, step_str_list, top20p_step_ids)
            record_json_dict['reflect'][x_name_method_str]['top20p_reflect_response'] = top20p_reflect_response
            top20p_reflect_correctness_judge_reply = judge_correctness(question, answer, [top20p_reflect_response])[0]
            top20p_reflect_correctness_bool = top20p_reflect_correctness_judge_reply is not None and 'no' not in top20p_reflect_correctness_judge_reply.lower()
            record_json_dict['reflect'][x_name_method_str]["top20p_reflect_correctness_judge_reply"] = top20p_reflect_correctness_judge_reply
            record_json_dict['reflect'][x_name_method_str]["top20p_reflect_correctness_bool"] = top20p_reflect_correctness_bool






    record_json['data'].append(record_json_dict)
    with open(save_filename + '.json', 'w') as json_file:
        json.dump(record_json, json_file, indent=4)
    if len(record_json['data']) >= args.num_samples:
        break
