# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import sys

def extract_solution(solution_str, method="strict"):
    assert method in ["strict", "flexible"]

    if method == "strict":
        # this also tests the formatting of the model
        solution = re.search("#### (\\-?[0-9\\.\\,]+)", solution_str)
        if solution is None:
            final_answer = None
        else:
            final_answer = solution.group(0)
            final_answer = final_answer.split("#### ")[1].replace(",", "").replace("$", "")
    elif method == "flexible":
        answer = re.findall("(\\-?[0-9\\.\\,]+)", solution_str)
        final_answer = None
        if len(answer) == 0:
            # no reward is there is no answer
            pass
        else:
            invalid_str = ["", "."]
            # find the last number that is not '.'
            for final_answer in reversed(answer):
                if final_answer not in invalid_str:
                    break
    return final_answer


def compute_score(prompts, completions, answer, **reward_kwargs):
    """The scoring function for GSM8k.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    method = "strict"
    format_score = 0.0
    score = 1.0
    scores = []
    for soln, gd_truth in zip(completions, answer):
        soln = soln[0]['content']
        # print(soln)
        generated_answer = extract_solution(solution_str=soln, method=method)
        if generated_answer is None:
            return [0]
        else:
            if generated_answer == gd_truth:
                scores.append(score)
            else:
                scores.append(format_score)
    return scores


import re
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer

# Load and prep dataset

def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

def extract_hash_answer(text: str) -> str | None:
    if "####" not in text:
        return None
    return text.split("####")[1].strip().replace(",", "").replace("$", "")

# uncomment middle messages for 1-shot prompting
def get_gsm8k_questions(split = "train") -> Dataset:
    instruction_following = 'Let\'s think step by step and output the final answer after "####".'
    data = load_dataset('openai/gsm8k', 'main')[split] # type: ignore
    data = data.map(lambda x, idx: { # type: ignore
        'prompt': [
            {'role': 'user', 'content': x['question'] + " " + instruction_following}, 
        ],
        "ability": "math",
        'reward_model': {'style': 'rule', 'ground_truth': extract_hash_answer(x['answer'])},
        'extra_info': {
            'split': split,
            'index': idx,
            'question': x['question'],
            'answer': x['answer']
        },
        'answer': extract_hash_answer(x['answer'])
    }, with_indices=True) # type: ignore
    return data # type: ignore

dataset = get_gsm8k_questions()

model_name = "meta-llama/Llama-3.2-1B-Instruct"
# model_name = "Qwen/Qwen2.5-1.5B-Instruct"

if "Llama" in model_name:
    output_dir = "outputs/Llama-1B-GRPO"
    run_name = "Llama-1B-GRPO-gsm8k"
else:
    output_dir="outputs/Qwen-1.5B-GRPO"
    run_name="Qwen-1.5B-GRPO-gsm8k"


batch_size = int(sys.argv[1])
training_args = GRPOConfig(
    output_dir=output_dir,
    run_name=run_name,
    learning_rate=5e-6, #actor_rollout_ref.actor.optim.lr
    adam_beta1 = 0.9,  # default with fsdp worker at 0.9 non configurable
    adam_beta2 = 0.99, # default with fsdp worker at 0.999
    weight_decay = 0.1,  # optim.weight_decay
    warmup_ratio = 0.1, # actor_rollout_ref.actor.optim.lr_warmup_steps_ratio
    lr_scheduler_type='cosine', # actor_rollout_ref.actor.optim.lr_scheduler default
    logging_steps=1,  ## mayeb actor_rollout_ref.actor.optim.total_training_steps (-1, must be overridden by programs)
    bf16=True, # model.model_dtype (default fp32)
    per_device_train_batch_size=batch_size, # data.train_batch_size (default 1024) or actor_rollout_ref.actor.ppo_mini_batch_size (default 256)
    gradient_accumulation_steps=4,
    num_generations=4, #actor_rollout_ref.rollout.n default ?5
    max_prompt_length=256, #data.max_prompt_length (default 512)
    max_completion_length=3072, #data.max_response_length (default 512)
    num_train_epochs=1, # trainer.total_epochs
    save_steps=100,  #trainer.save_freq
    max_grad_norm=0.1, #actor_rollout_ref.actor.grad_clip
    log_on_each_node=False, # not used
    use_vllm=True, # actor_rollout_ref.rollout.name (hf/vllm/sglang)
    vllm_mode="colocate", # not there in Verl
    vllm_tensor_parallel_size=1, #actor_rollout_ref.rollout.tensor_model_parallel_size
    vllm_gpu_memory_utilization=0.1, #actor_rollout_ref.rollout.gpu_memory_utilization
    max_steps=int(128 / batch_size), # actor_rollout_ref.actor.optim.total_training_steps
    push_to_hub=False,
    report_to='wandb'
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map=None
).to("cuda")
        
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# use peft at your own risk; not working for me with multi-GPU training
trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[
        compute_score],
    args=training_args,
    train_dataset=dataset
)
trainer.train()