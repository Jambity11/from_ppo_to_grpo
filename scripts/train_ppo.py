# -*- coding: utf-8 -*-
"""Minimal handwritten PPO-clip for learning, not a production RLHF stack."""

from __future__ import annotations

import argparse
import copy

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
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


def answer_reward(text: str, answer: str) -> float:
    """Verifiable correctness plus a small conciseness bonus."""
    text = text.strip()
    return float(answer.casefold() in text.casefold()) + (0.2 if 0 < len(text) <= 40 else 0.0)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the handwritten PPO lab")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--output-dir", default="ppo-output")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PPO 全参数训练需要 CUDA GPU；请在 Colab 中选择 GPU 运行时。")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    class ActorCritic(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.lm = lm
            self.value_head = nn.Linear(lm.config.hidden_size, 1, dtype=torch.float32)
            nn.init.normal_(self.value_head.weight, std=1e-3)
            nn.init.zeros_(self.value_head.bias)

        def forward(self, input_ids, attention_mask):
            out = self.lm(input_ids=input_ids, attention_mask=attention_mask,
                          output_hidden_states=True, use_cache=False)
            # The value head stays FP32; this conversion also supports BF16 LMs.
            values = self.value_head(out.hidden_states[-1].float()).squeeze(-1)
            return out.logits, values

        def generate(self, *positional, **keywords):
            return self.lm.generate(*positional, **keywords)

    def selected_logprobs(logits, ids):
        logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
        return logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)

    # Keep trainable master weights FP32. This is slower than a production mixed-
    # precision stack but robust on a T4 and avoids BF16/value-head mismatches.
    lm = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    ref_model = copy.deepcopy(lm).eval()
    ref_model.requires_grad_(False)
    actor_critic = ActorCritic(lm).to(device).train()
    ref_model.to(device)
    optimizer = torch.optim.AdamW(actor_critic.parameters(), lr=5e-6)

    gamma, gae_lambda = 1.0, 0.95
    clip_range, value_coef, kl_coef = 0.2, 0.1, 0.05
    max_new_tokens, ppo_epochs = 48, 2

    for step in range(args.steps):
        prompt, expected = TASKS[step % len(TASKS)]
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
        prompt_length = encoded.input_ids.shape[1]

        actor_critic.eval()
        with torch.no_grad():
            full_ids = actor_critic.generate(
                **encoded, do_sample=True, temperature=1.0, top_p=0.95,
                max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
            )
        actor_critic.train()
        response_ids = full_ids[:, prompt_length:]
        if response_ids.numel() == 0:
            continue
        text = tokenizer.decode(response_ids[0], skip_special_tokens=True)
        task_reward = answer_reward(text, expected)
        attention_mask = torch.ones_like(full_ids)

        with torch.no_grad():
            old_logits, old_values_all = actor_critic(full_ids, attention_mask)
            ref_logits = ref_model(input_ids=full_ids, attention_mask=attention_mask).logits
            old_logp = selected_logprobs(old_logits, full_ids)[:, prompt_length - 1:]
            ref_logp = selected_logprobs(ref_logits, full_ids)[:, prompt_length - 1:]
            values = old_values_all[:, prompt_length - 1:-1]

            # Sampled KL is a per-token shaping penalty in the rollout reward.
            rewards = -kl_coef * (old_logp - ref_logp).squeeze(0)
            rewards[-1] += task_reward

            # This lab treats EOS and max-length as terminal: V(terminal) = 0.
            advantages = torch.zeros_like(rewards)
            last_gae = torch.zeros((), device=device)
            next_value = torch.zeros((), device=device)
            for t in reversed(range(rewards.shape[0])):
                delta = rewards[t] + gamma * next_value - values[0, t]
                last_gae = delta + gamma * gae_lambda * last_gae
                advantages[t] = last_gae
                next_value = values[0, t]
            returns = advantages + values.squeeze(0)

        # Keep raw advantages: standardizing tokens of one trajectory can turn
        # a uniformly good trajectory into arbitrary positive/negative actions.
        for _ in range(ppo_epochs):
            logits, value_all = actor_critic(full_ids, attention_mask)
            new_logp = selected_logprobs(logits, full_ids)[:, prompt_length - 1:]
            new_values = value_all[:, prompt_length - 1:-1]
            ratio = torch.exp(new_logp - old_logp)
            unclipped = ratio * advantages.unsqueeze(0)
            clipped = ratio.clamp(1 - clip_range, 1 + clip_range) * advantages.unsqueeze(0)
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = F.mse_loss(new_values, returns.unsqueeze(0))
            loss = policy_loss + value_coef * value_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_critic.parameters(), 1.0)
            optimizer.step()

        if step % 5 == 0:
            sampled_kl = (old_logp - ref_logp).mean().item()
            print(f"step={step:03d} reward={task_reward:.1f} "
                  f"policy_loss={policy_loss.item():.3f} value_loss={value_loss.item():.3f} "
                  f"sampled_kl={sampled_kl:.3f} answer={text[:50]!r}")

    final_dir = f"{args.output_dir}/final"
    actor_critic.lm.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"训练完成，模型已保存到 {final_dir}")


if __name__ == "__main__":
    main()
