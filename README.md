# Uncertainty Localization in LLM Reasoning via Embedding Perturbations


### Setups
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=<your_key>   # used by the LLM judge
```

### Localizing Uncertain Steps: First Wrong Steps
```bash
python compare_record.py --model meta-llama/Meta-Llama-3.1-8B-Instruct --ds math --subset 0 --num_samples 10
```
`--ds` is one of `math` / `gsm8k` / `bbh`; `--subset` indexes the MATH / BBH subject list.
Results: `results/compare_record/<num_samples>_<ds>_<subset>_<model>_<T>_<seed>[_correctness<k>].json`

### Localizing Uncertain Steps: Fragile Correct Steps
```bash
python compare_record.py --model meta-llama/Meta-Llama-3.1-8B-Instruct --ds math --subset 0 --num_samples 10 --record_response_correctness 1
python compare_risk.py   --model meta-llama/Meta-Llama-3.1-8B-Instruct --ds math --subset 0 --num_samples 10
```
Run `compare_record.py` with `--record_response_correctness 1` first, and use the same arguments for both scripts; `compare_risk.py` reads `results/compare_record/..._correct.json`.
Results: `results/compare_risk/<num_samples>_<ds>_<subset>_<model>_<T>_<seed>.json`

### Practical Utility
```bash
python compare_practical.py --model meta-llama/Meta-Llama-3.1-8B-Instruct --ds math --subset 0 --num_samples 10
```
Results: `results/compare_practical/<num_samples>_<ds>_<subset>_<model>_<T>_<seed>.json`
