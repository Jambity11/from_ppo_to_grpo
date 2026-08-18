# from_ppo_to_grpo

自学强化学习算法（RLHF）的 lab 仓库。主线是从 **PPO** 到 **GRPO**：PPO 用 PyTorch 手写实现（方便看懂每一步），GRPO 用 trl 的 `GRPOTrainer`，配合博客记录实验。

> 项目格言：**以真正理解 PPO-clip 为你的 reward。** 跑通代码只是手段，能讲清楚那个裁剪公式才是目标。

## 这个仓库是什么

一个"小而聚焦"的自学项目，不是生产级框架。目标只有一个：**真正搞懂 PPO-clip，再对比学一个 GRPO。** 仓库里同时放着理论文档、可运行的代码，以及博客的书写位置，让"学"和"练"同步。

## 仓库结构

```
from_ppo_to_grpo/
├── README.md               # 你在这里
├── requirements.txt        # 依赖
├── docs/
│   ├── 01-rlhf-理论.md      # 从零理解 RLHF、PPO、GRPO（先读这个）
│   └── 02-学习路线.md        # 大佬学习路线解读 + 与本项目的对应关系
├── scripts/
│   ├── train_ppo.py        # PPO 训练脚本（纯 PyTorch 手写实现，教学向）
│   └── train_grpo.py       # GRPO 训练脚本（GRPOTrainer）
├── blog/                   # 博客文章（markdown），和代码版本放一起
└── experiments/            # 实验结果、日志、图表
```

## 快速开始（Colab）

用的小模型是 **Qwen2.5-0.5B-Instruct**（5 亿参数），全参数微调也能放进 Colab 免费 T4，训练很快。

1. 打开 Google Colab，新建 notebook，把运行时设为 **GPU（T4）**。
2. 安装依赖：

   ```python
   !pip install -q transformers datasets accelerate trl
   ```

3. 把 `scripts/train_grpo.py` 或 `scripts/train_ppo.py` 的**内容整段复制**进一个 cell 运行。

   或者直接上传脚本文件后运行：

   ```python
   !python train_grpo.py
   ```

4. 观察日志里的 reward 曲线往上走，就说明跑通了。

> 提示：脚本里用的是规则奖励函数（按回答长度打分），纯粹为了教学。真实项目里要换成奖励模型，见 `docs/01-rlhf-理论.md` 第 1 节的说明。

## 学习路线图

```
REINFORCE（最原始起点）
   → PPO（加裁剪 + Critic，变稳）
      → GRPO（删掉 Critic，用组内比较）
         → DPO（干脆不用 RL 了）
```

- **主线（现在做）**：搞懂 PPO-clip → 对比学 GRPO → 写博客。
- **副线（学完补一个）**：DPO。
- **未来（写在这里，现在不碰）**：verl / openrlhf、分布式训练（DeepSpeed / FSDP / Megatron-LM）、推理加速（vllm / sglang）。

详细解读见 `docs/02-学习路线.md`。

## 博客怎么写

建议按这个结构写每一篇实验博客：

```
1. 我读论文读懂了什么（用自己的话，不用公式也行）
2. 我做了什么实验（超参、数据、环境）
3. 结果是什么（贴 reward/KL 曲线）
4. 我的解释（为什么是这个结果，哪些和预期一致、哪些意外）
```

> 费曼技巧：如果你能把 GRPO 讲给一个没学过的人听明白，你才是真的懂了。

## 后续计划（Roadmap）

- [ ] 跑通 PPO 和 GRPO 的最小实验，reward 曲线往上走
- [ ] 做控制变量对比：固定数据/种子，对比 PPO vs GRPO
- [ ] 接入真实奖励模型（替代规则奖励）
- [ ] 学 DPO，写第三篇博客
- [ ] （远期）用 verl 上多卡、训更大的模型
