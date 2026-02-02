# S-DPO (Softmax Direct Preference Optimization) 复现报告

## 论文信息
- **论文**: On Softmax Direct Preference Optimization for Recommendation
- **仓库**: https://github.com/chenyuxin1999/S-DPO

## 环境配置

### 1. 创建虚拟环境
```bash
cd /workspace/paper_reproductions/S-DPO
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

主要依赖:
- torch 2.2.2+cu117
- transformers
- trl (0.26.2)
- peft
- accelerate
- bitsandbytes
- datasets

### 3. 数据准备
示例数据已包含在 `sample_data/lastfm-sft-cans20/` 目录:
- lastfm-train.json (38MB, 47,872 样本)
- lastfm-val.json (2.1MB)
- lastfm-test.json (1.9MB)

数据格式:
```json
{
  "historyList": "Artist1::Artist2::Artist3",
  "itemList": ["Candidate1", "Candidate2", ..., "Candidate20"],
  "trueSelection": "CorrectArtist"
}
```

## 训练流程

### 方法概述
S-DPO 是一种针对推荐系统优化的 DPO 变体，包含三个阶段:
1. **SFT (Supervised Fine-Tuning)**: 使用正例进行监督微调
2. **DPO (Direct Preference Optimization)**: 使用偏好对进行优化
3. **S-DPO (Softmax DPO)**: 使用 softmax 损失结合多个负例进行优化

### 1. SFT 训练
```bash
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
bash sft.sh
```

或手动运行:
```bash
torchrun --nproc_per_node 1 --master_port=25642 sft.py \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --batch_size 4 \
    --gradient_accumulation_steps 8 \
    --dataset lastfm \
    --prompt_path ./prompt/music.txt \
    --logging_dir ./logs \
    --output_dir ./output/sft \
    --learning_rate 1e-5 \
    --num_train_epochs 5
```

### 2. DPO 训练
```bash
bash dpo.sh
```

### 3. S-DPO 训练
```bash
bash softmax_dpo.sh
```

### 4. 推理评估
```bash
bash inference.sh
```

## 实验结果

### 完整训练结果 (TinyLlama-1.1B)

#### 训练配置
| 参数 | 值 |
|------|-----|
| 基础模型 | TinyLlama/TinyLlama-1.1B-Chat-v1.0 |
| 量化方式 | 4-bit NF4 |
| 计算精度 | bf16 |
| LoRA rank | 8 |
| LoRA alpha | 32 |
| 可训练参数 | 2.25M (0.2%) |

#### SFT 训练
| 指标 | 值 |
|------|-----|
| 训练样本 | 47,872 |
| Epochs | 5 |
| Batch size | 4 (有效 32) |
| 训练时间 | ~2.5 小时 |
| 最终损失 | ~2.45 |
| 输出路径 | ./output/sft/final |

#### DPO 训练
| 指标 | 值 |
|------|-----|
| 训练样本 | 3,000 |
| Epochs | 1 |
| 训练时间 | ~18 分钟 |
| 最终损失 | ~0.69 |
| 输出路径 | ./output/dpo/final |

#### S-DPO 训练
| 指标 | 值 |
|------|-----|
| 训练样本 | 3,000 |
| 负例数量 | 3 |
| Beta | 0.1 |
| Epochs | 1 |
| 训练时间 | ~58 分钟 |
| 最终损失 | ~1.35 |
| 输出路径 | ./output/sdpo/final |

### 评估结果 (200 测试样本)

| Method | Accuracy | Valid Ratio | Correct | Valid |
|--------|----------|-------------|---------|-------|
| SFT    | 6.00%    | 95.50%      | 12      | 191   |
| DPO    | 6.00%    | 95.00%      | 12      | 190   |
| S-DPO  | 4.50%    | 92.50%      | 9       | 185   |

**注意**: 由于使用较小的 TinyLlama-1.1B 模型（而非论文中的 LLaMA-7B），准确率较低。Valid Ratio 表示模型生成的推荐是有效候选项的比例。

### LoRA 配置
- r (rank): 8
- lora_alpha: 32
- lora_dropout: 0.1
- target_modules: k_proj, v_proj, q_proj, o_proj

### 量化配置
- 4-bit 量化 (NF4)
- bf16 计算精度

## 复现状态

### 已完成
- [x] 克隆仓库
- [x] 创建虚拟环境
- [x] 安装依赖 (TRL 0.26.2)
- [x] 数据加载验证
- [x] SFT 训练测试 (TinyLlama)
- [x] 模型保存验证
- [x] 完整 SFT 训练 (5 epochs)
- [x] DPO 训练 (1 epoch)
- [x] S-DPO 训练 (1 epoch, 3 negatives)
- [x] 推理评估

### 完成说明
本复现使用 TinyLlama-1.1B 模型代替 LLaMA-7B，完整走通了 S-DPO 三阶段训练流程：
1. SFT → DPO → S-DPO
2. 所有模型检查点已保存
3. 评估结果显示模型能够生成有效的推荐候选（Valid Ratio > 90%）

## 硬件要求
- **测试训练**: 1张 GPU (约 4GB 显存, 4-bit 量化)
- **完整训练**: 4张 GPU (原始配置)
- **显存**: 使用 4-bit 量化可显著减少显存需求

## 环境变量设置 (RTX 4000 系列)
```bash
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
```

## 论文报告结果 (LastFM 数据集)

| Method | HR@1 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|--------|------|------|-------|--------|---------|
| SFT | 13.02 | 28.34 | 36.71 | 20.68 | 23.89 |
| DPO | 13.21 | 28.77 | 36.93 | 20.98 | 24.14 |
| S-DPO | **14.09** | **29.98** | **38.42** | **22.03** | **25.33** |

## 代码适配说明

### TRL 版本兼容性
新版 TRL (0.26.x) 的 API 有所变化:
- `DataCollatorForCompletionOnlyLM` 已移除
- 使用 `SFTConfig` 替代 `TrainingArguments`
- `tokenizer` 参数改为 `processing_class`

### 模型兼容性
代码支持多种 LLaMA 系列模型:
- LLaMA-7B (原始配置)
- LLaMA-3 (自动检测)
- TinyLlama-1.1B (测试用)

## 参考

```bibtex
@article{chen2024softmax,
  title={On Softmax Direct Preference Optimization for Recommendation},
  author={Chen, Yuxin and others},
  journal={arXiv preprint},
  year={2024}
}
```
