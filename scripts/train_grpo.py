# -*- coding: utf-8 -*-
"""A small, runnable GRPO lab built around TRL's GRPOTrainer.

Importing this module never downloads a model or starts training, so its reward
functions can be tested independently.
"""

from __future__ import annotations

import argparse
from typing import Any

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Verifiable tasks deliberately create reward variance inside each GRPO group.
# With the old length reward almost every completion got 1, hence advantage=0.
TASKS = [
    ("2 + 2 等于几？只回答数字。", "4"),
    ("法国的首都是哪里？只回答城市名。", "巴黎"),
    ("水的化学式是什么？只回答化学式。", "H2O"),
    ("一年有多少个月？只回答数字。", "12"),
    ("地球唯一的天然卫星叫什么？", "月球"),
    ("Python 中表示真值的关键字是什么？", "True"),
    ("十进制的 10 转成二进制是多少？", "1010"),
    ("植物吸收二氧化碳并释放氧气的过程叫什么？", "光合作用"),
]


def completion_text(completion: Any) -> str:
    """Accept plain-text and conversational completions returned by TRL."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def correctness_reward(completions, answer, **_kwargs):
    """Give 1 when a completion contains its reference answer, otherwise 0."""
    return [float(str(expected).casefold() in completion_text(c).strip().casefold())
            for c, expected in zip(completions, answer)]


def concise_reward(completions, **_kwargs):
    """Small shaping reward for a direct, non-empty answer."""
    return [0.2 if 0 < len(completion_text(c).strip()) <= 40 else 0.0
            for c in completions]


def parse_args():
    parser = argparse.ArgumentParser(description="Run the minimal GRPO lab")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--output-dir", default="grpo-output")
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GRPO 全参数训练需要 CUDA GPU；请在 Colab 中选择 GPU 运行时。")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_dict({
        "prompt": [[{"role": "user", "content": prompt}] for prompt, _ in TASKS],
        "answer": [answer for _, answer in TASKS],
    })

    config = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=1e-5,
        # The generation batch size must be divisible by num_generations.
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_completion_length=64,
        beta=0.04,
        max_steps=args.max_steps,
        logging_steps=1,
        save_strategy="no",
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        report_to="none",
        seed=args.seed,
    )

    # Do not pre-cast trainable weights to FP16: GradScaler cannot unscale FP16
    # parameter gradients. Trainer owns mixed precision and keeps safe weights.
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[correctness_reward, concise_reward],
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    final_dir = f"{args.output_dir}/final"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"训练完成，模型已保存到 {final_dir}")


if __name__ == "__main__":
    main()
