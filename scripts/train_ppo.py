# -*- coding: utf-8 -*-
"""
手写精简版 PPO（教学用，Colab 免费 T4 可跑）

为什么要手写？
  trl 在 2025 年删掉了旧的 PPOTrainer，新 PPO 又要求"奖励模型 + 价值模型"，对入门太重。
  为了让你【真正看懂 PPO-clip 到底在干什么】，这里用纯 PyTorch + transformers 手写一个
  最小但完整的 PPO 训练循环，每一步都对应 PPO 论文里的一个环节。

这不是生产代码，做了几处教学简化：
  - 每次只处理 1 个 prompt（真实 PPO 会先收集一批经验再统一更新）
  - 奖励是规则函数（按长度打分），真实项目应换成奖励模型
  - 价值头 = 挂在最后一层隐状态上的一个小线性层（这就是 PPO 里的 Critic）

PPO 的完整流程（对照 docs/01-rlhf-理论.md 第 5 节）：
  采样回答(rollout) -> 打分 -> 算旧概率/价值 -> 用 GAE 算优势 -> 裁剪更新 + 价值损失 + KL 惩罚
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 在 Colab 里先跑这行（本地去掉行首的 !）
# !pip install -q transformers

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token


# ========== 1. Actor-Critic：策略模型(演员) + 价值头(评论家) ==========
class ActorCritic(nn.Module):
    """把语言模型和一个小价值头包在一起。价值头就是 PPO 里的 Critic。"""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        # 价值头：把最后一层隐状态映射成一个标量 V(s)，用来"预测未来能得多少分"
        self.value_head = nn.Linear(lm.config.hidden_size, 1)
        # 初始化成接近 0，避免一开始价值预测乱飞
        nn.init.normal_(self.value_head.weight, std=1e-3)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids, attention_mask):
        out = self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        logits = out.logits                        # (1, L, vocab)
        hidden = out.hidden_states[-1]             # (1, L, hidden_size)，最后一层隐状态
        values = self.value_head(hidden).squeeze(-1)  # (1, L)，每个位置的价值 V
        return logits, values

    def generate(self, input_ids, attention_mask, **kwargs):
        return self.lm.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)


# ========== 2. 加载模型 + 参考模型 ==========
lm = AutoModelForCausalLM.from_pretrained(MODEL_NAME)  # 先加载到 CPU
ref_model = copy.deepcopy(lm)                          # 参考模型：冻结不动，用来算 KL 惩罚
ref_model.eval()
for p in ref_model.parameters():
    p.requires_grad_(False)

actor_critic = ActorCritic(lm).to(device)
ref_model = ref_model.to(device)
actor_critic.train()

optimizer = torch.optim.AdamW(actor_critic.parameters(), lr=5e-6)


# ========== 3. 工具函数：从 logits 算出每个 token 的对数概率 ==========
def logprobs_from_logits(logits, input_ids):
    """
    logits: (1, L, vocab)
    返回 (1, L-1)：第 t 个元素 = "在第 t 个 token 之后，模型对第 t+1 个 token 的 log 概率"
    （语言模型是"根据前面的词预测下一个词"，所以要错一位）
    """
    logp = torch.log_softmax(logits, dim=-1)   # 每个位置的词表概率分布取 log
    shifted = logp[:, :-1, :]                  # 去掉最后一位（它没有"下一个 token"）
    ids = input_ids[:, 1:]                     # 实际的"下一个 token"
    return shifted.gather(-1, ids.unsqueeze(-1)).squeeze(-1)


# ========== 4. 奖励函数（规则版，教学用） ==========
def reward_fn(text):
    t = text.strip()
    if len(t) == 0:
        return 0.0
    if 5 <= len(t) <= 200:
        return 1.0
    return 0.5


# ========== 5. 超参数 ==========
prompts = [
    "请用一句话解释什么是机器学习。",
    "为什么天空是蓝色的？",
    "2 + 2 等于几？",
    "写一首关于月亮的五言诗。",
    "什么是光合作用？",
    "请推荐三本适合初学者的编程书。",
    "地球绕太阳一圈需要多久？",
    "如何保持每天早起的习惯？",
]
gamma = 1.0          # 折扣因子：LLM 里通常取 1（把最后的奖励原样传回去）
lam = 0.95           # GAE 的 lambda：控制"偏差/方差"的折中
cliprange = 0.2      # ★ PPO 的裁剪范围 [0.8, 1.2]，只许小步走
kl_coef = 0.05       # KL 惩罚系数：越大越"不敢"偏离参考模型
vf_coef = 0.1        # 价值损失的权重
max_new_tokens = 64
num_ppo_epochs = 2   # 每批数据上做几次 PPO 更新
total_steps = 200


# ========== 6. 训练循环 ==========
for step in range(total_steps):
    prompt = prompts[step % len(prompts)]
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_ids = enc["input_ids"]              # (1, Lp)
    prompt_mask = enc["attention_mask"]

    # --- (a) rollout：让策略模型采样生成回答（"探索"） ---
    with torch.no_grad():
        full_ids = actor_critic.generate(
            prompt_ids, attention_mask=prompt_mask,
            do_sample=True, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    Lp = prompt_ids.shape[1]
    response_ids = full_ids[:, Lp:]            # (1, Lr)，回答部分的 token
    if response_ids.shape[1] == 0:
        continue                               # 空回答直接跳过
    response_text = tokenizer.decode(response_ids[0], skip_special_tokens=True)

    # --- (b) 打分 ---
    reward = reward_fn(response_text)

    # --- (c) 算旧概率、价值、参考概率（全部不计算梯度） ---
    ones_mask = torch.ones_like(full_ids)
    with torch.no_grad():
        logits, values = actor_critic(full_ids, attention_mask=ones_mask)
        old_logprobs = logprobs_from_logits(logits, full_ids)[:, Lp - 1:]      # (1, Lr)
        ref_logits = ref_model(input_ids=full_ids, attention_mask=ones_mask).logits
        ref_logprobs = logprobs_from_logits(ref_logits, full_ids)[:, Lp - 1:]  # (1, Lr)

    # 价值 V：回答第 i 个 token"之前"的状态价值 = values 的第 Lp+i-1 位
    values_resp = values[:, Lp - 1 : -1]       # (1, Lr)
    bootstrap = values[0, -1]                  # 最后一个状态的价值（截断处的 bootstrap）

    # --- (d) 用 GAE 算优势 advantage ---
    # 奖励只放在最后一个 token 上，其余位置是 0
    rewards = torch.zeros(response_ids.shape[1], device=device)
    rewards[-1] = reward
    advantages = []
    last_gae = 0.0
    next_value = bootstrap
    for t in reversed(range(response_ids.shape[1])):
        delta = rewards[t] + gamma * next_value - values_resp[0, t]
        last_gae = delta + gamma * lam * last_gae
        advantages.append(last_gae)
        next_value = values_resp[0, t]
    advantages = torch.stack(advantages[::-1])       # (Lr,)
    returns = advantages + values_resp[0]            # (Lr,)，价值头要拟合的目标

    # 优势标准化，训练更稳
    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # --- (e) PPO 更新：裁剪目标 + 价值损失 + KL 惩罚 ---
    for _ in range(num_ppo_epochs):
        logits_new, values_new = actor_critic(full_ids, attention_mask=ones_mask)
        new_logprobs = logprobs_from_logits(logits_new, full_ids)[:, Lp - 1:]  # (1, Lr)
        values_new_resp = values_new[:, Lp - 1 : -1]                            # (1, Lr)

        # ★ PPO-clip：概率比 + 裁剪（这就是 PPO 的核心）
        ratio = torch.exp(new_logprobs - old_logprobs)                          # 新概率 / 旧概率
        surr1 = ratio * adv.unsqueeze(0)                                        # 正常目标
        surr2 = torch.clamp(ratio, 1 - cliprange, 1 + cliprange) * adv.unsqueeze(0)  # 裁剪目标
        policy_loss = -torch.min(surr1, surr2).mean()                           # min 后取负（最大化→最小化）

        # 价值损失：让 Critic 预测逼近 GAE 算出的 return
        value_loss = F.mse_loss(values_new_resp, returns.unsqueeze(0))

        # KL 惩罚：防止策略离参考模型太远（reward hacking）
        kl = (new_logprobs - ref_logprobs).mean()

        loss = policy_loss + vf_coef * value_loss + kl_coef * kl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if step % 10 == 0:
        print(f"step={step} reward={reward:.2f} policy_loss={policy_loss.item():.3f} "
              f"value_loss={value_loss.item():.3f} kl={kl.item():.3f}")

# 保存策略模型（value head 是辅助的，这里只存语言模型）
actor_critic.lm.save_pretrained("./ppo-final")
tokenizer.save_pretrained("./ppo-final")
print("训练完成！模型已保存到 ./ppo-final")
