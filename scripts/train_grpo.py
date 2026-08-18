# -*- coding: utf-8 -*-
"""
GRPO 微调示例（Colab 免费 T4 可跑通）

算法：GRPO (Group Relative Policy Optimization)
库：transformers（加载模型）+ trl（GRPO 训练循环）
模型：Qwen/Qwen2.5-0.5B-Instruct（5 亿参数，全参数微调也能放进 T4 的 16GB 显存）

原理回顾（详见 docs/01-rlhf-理论.md）：
  GRPO 对每个 prompt 采样一组(G条)回答，分别打分后做"组内标准化"，
  用 (分数 - 组平均) / 组标准差 当作优势，从而【不需要单独训一个 Critic 网络】。
  然后用和 PPO 一样的裁剪技巧更新模型，并加 KL 惩罚防止跑偏。
"""

# ========== 0. 安装依赖 ==========
# 在 Colab 里运行这一行（本地环境请去掉行首的 !）
# !pip install -q transformers datasets accelerate trl

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

# ========== 1. 加载模型和分词器 ==========
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # 很小的指令模型，T4 免费 GPU 就能跑

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 该模型没有 pad_token，训练需要 padding，就用 eos_token 顶替
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,  # fp16：省一半显存。T4 不支持 bf16 加速，用 fp16 更合适
    device_map="auto",          # 自动放到可用的 GPU 上
)

# ========== 2. 准备数据集 ==========
# GRPO 只需要 prompt，回答由模型自己生成（这就是"探索"）。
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
# 把 prompt 包成 Dataset 对象，列名必须叫 "prompt"
train_dataset = Dataset.from_dict({"prompt": prompts})

# ========== 3. 定义奖励函数 ==========
# GRPO 会对每个 prompt 采样一组(G条)回答，奖励函数给每条回答打分。
# 这里用简单的规则奖励（按长度打分），纯粹为了教学。
# 真实项目里，这里应该换成"奖励模型"或更复杂的规则（见 docs/01-rlhf-理论.md）。
def reward_fn(completions, **kwargs):
    """输入一批生成好的回答(字符串列表)，返回等长的分数列表(0~1)。"""
    rewards = []
    for c in completions:
        if len(c.strip()) == 0:
            rewards.append(0.0)          # 空回答：0 分
        elif len(c) < 5:
            rewards.append(0.2)          # 太短：0.2 分
        elif len(c) > 200:
            rewards.append(0.5)          # 太啰嗦：0.5 分
        else:
            rewards.append(1.0)          # 长度适中：1 分
    return rewards

# ========== 4. GRPO 训练参数 ==========
training_args = GRPOConfig(
    output_dir="./grpo-output",           # 输出目录
    learning_rate=5e-5,                   # 学习率
    per_device_train_batch_size=1,        # 每张卡每个 step 处理 1 个 prompt
    gradient_accumulation_steps=4,        # 累积 4 个 step 再更新一次参数（等效 batch=4）
    num_generations=4,                    # ★ 每个 prompt 采样几条回答（组大小 G），GRPO 的核心
    max_completion_length=128,            # 生成回答的最大 token 数
    beta=0.04,                            # KL 惩罚系数：越大越"不敢"偏离参考模型
    num_train_epochs=1,                   # 训练轮数
    logging_steps=1,                      # 每 1 步打印一次日志
    save_steps=50,                        # 每 50 步保存一次
    fp16=True,                            # T4 用 fp16；新显卡(A100/A10/4090 等)可换成 bf16=True
    report_to="none",                     # 不接 wandb，避免额外配置
)

# ========== 5. 创建训练器并开始训练 ==========
trainer = GRPOTrainer(
    model=model,                # 策略模型（全参数，直接更新）
    reward_funcs=reward_fn,     # 奖励函数（可传多个，分数会相加）
    args=training_args,
    train_dataset=train_dataset,
    processing_class=tokenizer, # 分词器：GRPO 用它把 prompt 套上 chat 模板再 tokenize（新版参数名）
)
trainer.train()

# ========== 6. 保存模型 ==========
trainer.save_model("./grpo-final")
tokenizer.save_pretrained("./grpo-final")
print("训练完成！模型已保存到 ./grpo-final")
