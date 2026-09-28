import torch
import textdistance
import numpy as np
import openai
import os
from functools import partial
from concurrent.futures import ThreadPoolExecutor


openai.api_key = os.getenv("OPENAI_API_KEY")


def find_sublist(lst, sub):
    for i in range(len(lst) - len(sub) + 1):
        if lst[i:i+len(sub)] == sub:
            return i, i+len(sub)
    return -1, -1

def best_match_fixed_len(s1: str, s2: str, metric=textdistance.levenshtein):
    m = len(s2)
    best_i = 0
    best_d = float("inf")

    for i in range(0, len(s1) - m + 1):
        sub = s1[i:i+m]
        d = metric.normalized_distance(sub, s2)
        if d < best_d:
            best_d = d
            best_i = i

    return s1[best_i:best_i+m], best_d

def best_match_from_list(s1_list, s2: str, metric=textdistance.levenshtein):
    best_i = 0
    best_d = float("inf")

    for i, s1 in enumerate(s1_list):
        d = metric.normalized_distance(s1, s2)
        if d < best_d:
            best_d = d
            best_i = i

    return best_i

def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj

def api_inference(user_prompt, api_model, max_retries=5):
    try_times = 0
    while True:
        try:
            response = openai.chat.completions.create(model=api_model, messages=[ {"role": "user", "content": user_prompt}])
            response = response.choices[0].message.content
            return response
        except Exception as e:
            print("Failed, retrying...", e)
            try_times = try_times +1             
            if try_times >= max_retries:
                print("Tried too many times.")
                return None

def parallel_api_inference(user_prompts, api_model, max_retries=5, max_workers=8):
    '''
    given a list of strings as user_prompts to be parallelly inferring using api calls, return list
    of strings as responses to the prompts, in the same order as user_prompts.

    Each prompt is still sent as its own independent single-prompt query via api_inference (same
    one-prompt-in, one-answer-out call as calling api_inference directly), so per-query judgement
    correctness/fairness is unaffected -- only the waiting on independent queries is parallelized
    across a thread pool, since api_inference calls are I/O-bound (network) and safe to run
    concurrently.
    '''
    if not user_prompts:
        return []
    results = [None] * len(user_prompts)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(user_prompts))) as executor:
        future_to_idx = {
            executor.submit(api_inference, prompt, api_model, max_retries): idx
            for idx, prompt in enumerate(user_prompts)
        }
        for future, idx in future_to_idx.items():
            results[idx] = future.result()
    return results

@torch.no_grad()
def hf_sample(model, tokenizer, prompt_ids, n_rollout, temperature, max_new_tokens, seed):
    '''
    naive huggingface inference: run model.generate once per rollout on prompt_ids (list of int).

    return: output_token_ids_list (list of list of int, generated tokens only, keeps the final eos
    token if hit), output_text_list (list of str, decoded without special tokens) and
    output_text_finished_list (list of bool, whether each rollout hit an eos token rather than
    being cut off by max_new_tokens).
    '''
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids] if eos_ids is not None else [])
    eos_ids.add(tokenizer.eos_token_id)
    eos_ids = sorted(eos_ids)

    input_ids = torch.tensor([prompt_ids], device=model.device)
    attention_mask = torch.ones_like(input_ids)
    if temperature > 0:
        sampling_kwargs = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
    else:
        # temperature 0 means greedy decoding
        sampling_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    gen_kwargs = {"max_new_tokens": max_new_tokens, "eos_token_id": eos_ids, "pad_token_id": tokenizer.pad_token_id, **sampling_kwargs}

    torch.manual_seed(seed)
    output_token_ids_list, output_text_list, output_text_finished_list = [], [], []
    for _ in range(n_rollout):
        output = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        token_ids = output[0, len(prompt_ids):].tolist()
        finished = len(token_ids) > 0 and token_ids[-1] in eos_ids
        output_token_ids_list.append(token_ids)
        output_text_list.append(tokenizer.decode(token_ids, skip_special_tokens=True))
        output_text_finished_list.append(finished)
    return output_token_ids_list, output_text_list, output_text_finished_list

def step_split(text):
    if not text:
        return []

    n = len(text)
    out = []
    start = 0
    i = 0

    while i < n:
        c = text[i]
        split = False

        if c == "\n":
            split = True
        elif c == ".":
            prev_is_digit = i > 0 and text[i - 1].isdigit()
            next_is_digit = i + 1 < n and text[i + 1].isdigit()
            split = not (prev_is_digit and next_is_digit)
        elif c == "!":
            prev_is_digit = i > 0 and text[i - 1].isdigit()
            prev_is_bracket = i > 0 and text[i - 1] in ")]}"
            split = not prev_is_digit and not prev_is_bracket
        elif c == "?":
            split = True

        if not split or i - start <= 5:
            i += 1
            continue

        end = i + 1

        # Include trailing closers/spaces with sentence-ending punctuation.
        if c in ".!?":
            while end < n and text[end] in "\"')]}.":
                end += 1
            while end < n and text[end] in " \t\n\r":
                end += 1
        else:
            # Keep consecutive blank lines attached to the split chunk.
            while end < n and text[end] == "\n":
                end += 1
            while end < n and text[end] in " \t":
                end += 1

        part = text[start:end]
        if part:
            out.append(part)
        start = end
        i = end

    tail = text[start:]
    if tail:
        out.append(tail)
    return out


