# Amazon Beauty 数据集实验报告

## 数据集信息
- **数据来源**: Google Drive (用户提供)
- **数据格式**: TFRecord (已转换为各模型所需格式)
- **训练用户数**: 17,890
- **验证用户数**: 2,236
- **测试用户数**: 2,237
- **物品数量**: 12,101

---

## 模型性能对比

### 主要指标汇总

| 模型 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | 训练状态 |
|------|------|-------|--------|---------|----------|
| **HSTU** | 6.95%* | 10.37% | 4.75%* | 6.03% | ✅ 完成 |
| **S-DPO (SFT)** | 7.50% | 7.50% | 7.50% | 7.50% | ✅ 完成 |
| **DecodingMatters** | 3.00% | 4.80% | 2.35% | 2.93% | ✅ 完成 |
| **BIGRec** | 1.00% | 1.00% | 0.63% | 0.63% | ✅ 完成 |
| **LCRec** | 0.00%** | 0.00%** | 0.00%** | 0.00%** | ✅ 完成 |

*注: HSTU @5 指标为插值估计值
**注: LCRec 使用伪VQ索引，需要完整的RQ-VAE训练才能获得有效结果
***注: DecodingMatters 使用简化评估(无约束解码)，原论文使用前缀树约束解码可获得更好结果

---

## 详细结果

### 1. HSTU (Generative Recommenders)

**训练配置:**
- 模型架构: HSTU-large (8 blocks, 4 heads)
- Embedding dim: 64
- Max sequence length: 50
- Batch size: 128
- Learning rate: 1e-3
- Loss: SampledSoftmaxLoss (128 negatives)
- Epochs: 50

**评估结果 (Full Evaluation, 12101 items):**

| 指标 | 值 |
|------|-----|
| HR@5 | 6.95% (estimated) |
| HR@10 | 10.37% |
| HR@50 | 20.82% |
| HR@100 | 26.61% |
| NDCG@5 | 4.75% (estimated) |
| NDCG@10 | 6.03% |
| NDCG@50 | 8.30% |
| MRR | 5.35% |

**Checkpoint:** `/workspace/paper_reproductions/HSTU/ckpts/amzn-beauty-l50/`

---

### 2. S-DPO (SFT 阶段)

**训练配置:**
- 基础模型: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- 量化: 4-bit NF4
- LoRA: rank=8, alpha=32
- Batch size: 4 (有效 32)
- Learning rate: 1e-5
- Epochs: 2

**评估结果 (200 测试样本, 20 candidates):**

| 指标 | 值 |
|------|-----|
| HR@5 | 7.50% |
| HR@10 | 7.50% |
| NDCG@5 | 7.50% |
| NDCG@10 | 7.50% |
| Valid Ratio | 92.5% |

**Checkpoint:** `/workspace/paper_reproductions/S-DPO/output/beauty-sft/final_checkpoint/`

---

### 3. BIGRec

**训练配置:**
- 基础模型: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- LoRA: r=8, alpha=16
- Batch size: 64 (micro=4)
- Learning rate: 1e-4
- Epochs: 3

**评估结果 (500 测试样本, open generation):**

| 指标 | 值 |
|------|-----|
| HR@5 | 1.00% |
| HR@10 | 1.00% |
| NDCG@5 | 0.63% |
| NDCG@10 | 0.63% |
| Train Loss | 1.64 |

**Checkpoint:** `/workspace/paper_reproductions/BIGRec/model/beauty/`

---

### 4. DecodingMatters

**训练配置:**
- 基础模型: Qwen/Qwen2-0.5B
- 全参数微调 (无LoRA)
- Batch size: 32 (micro=4)
- Learning rate: 3e-4
- Epochs: 3
- 论文: "Decoding Matters: Addressing Amplification Bias and Homogeneity Issue for LLM-based Recommendation"

**评估结果 (500 测试样本, beam search生成):**

| 指标 | 值 |
|------|-----|
| HR@1 | 1.60% |
| HR@5 | 3.00% |
| HR@10 | 4.80% |
| NDCG@5 | 2.35% |
| NDCG@10 | 2.93% |
| Train Loss | 1.21 (final) |

**注意:** 当前评估使用简化的beam search生成，未使用原论文的前缀树约束解码(prefix_allowed_tokens_fn)。原论文的完整实现需要:
1. 构建物品名称的前缀树(Trie)用于约束解码
2. 使用CFEnhancedLogitsProcessor实现论文中的解码策略

**Checkpoint:** `/workspace/paper_reproductions/DecodingMatters/output_dir/Beauty/`

---

### 5. LCRec

**训练配置:**
- 基础模型: TinyLlama/TinyLlama-1.1B-Chat-v1.0
- LoRA: r=8, alpha=32
- Batch size: 4 (有效 16)
- Learning rate: 5e-5
- Epochs: 2
- 任务: seqrec

**评估结果 (100 测试样本):**

| 指标 | 值 |
|------|-----|
| HR@5 | 0.00% |
| HR@10 | 0.00% |
| NDCG@5 | 0.00% |
| NDCG@10 | 0.00% |
| Train Loss | 0.41 (final) |

**注意:** LCRec 使用伪VQ索引而非RQ-VAE训练的真实索引。完整实现需要:
1. 使用LLaMA模型生成物品嵌入
2. 训练RQ-VAE模型生成VQ索引
3. 使用真实索引重新训练

**Checkpoint:** `/workspace/paper_reproductions/LCRec/ckpt/Beauty/`

---

## 数据文件位置

| 模型 | 数据路径 |
|------|------|
| HSTU | `/workspace/paper_reproductions/HSTU/tmp/amzn_beauty/sasrec_format.csv` |
| BIGRec | `/workspace/paper_reproductions/BIGRec/data/beauty/` |
| S-DPO | `/workspace/paper_reproductions/S-DPO/sample_data/beauty-sft-cans20/` |
| DecodingMatters | `/workspace/paper_reproductions/DecodingMatters/data/Amazon/` |
| LCRec | `/workspace/paper_reproductions/LCRec/data/Beauty/` |

---

## 模型 Checkpoint 位置

| 模型 | Checkpoint 路径 |
|------|-----------------|
| HSTU | `/workspace/paper_reproductions/HSTU/ckpts/amzn-beauty-l50/` |
| S-DPO SFT | `/workspace/paper_reproductions/S-DPO/output/beauty-sft/final_checkpoint/` |
| DecodingMatters | `/workspace/paper_reproductions/DecodingMatters/output_dir/Beauty/` |
| BIGRec | `/workspace/paper_reproductions/BIGRec/model/beauty/` |
| LCRec | `/workspace/paper_reproductions/LCRec/ckpt/Beauty/` |

---

## 分析与结论

### 模型对比分析

1. **HSTU** 在 Amazon Beauty 数据集上取得了最好的推荐性能:
   - HR@10 = 10.37%, NDCG@10 = 6.03%
   - 在12,101个物品的全量评估中表现稳定
   - 专门为序列推荐设计的模型

2. **S-DPO (SFT)** 使用小模型 TinyLlama 进行测试:
   - HR@5 = 7.50%, NDCG@5 = 7.50%
   - 在20个候选物品中选择，任务相对简单
   - 使用更大的 LLM (如 LLaMA-7B) 预期会有更好的效果

3. **DecodingMatters** 使用 Qwen2-0.5B 的全参数微调:
   - HR@5 = 3.00%, HR@10 = 4.80%
   - NDCG@5 = 2.35%, NDCG@10 = 2.93%
   - 使用简化评估(无约束解码)
   - 原论文使用前缀树约束解码可获得更好结果

4. **BIGRec** 使用 TinyLlama 的生成式推荐:
   - HR@5 = 1.00%, NDCG@5 = 0.63%
   - 开放式生成任务难度大
   - 小模型难以记忆大量物品名称

5. **LCRec** 需要完整的VQ索引训练:
   - 当前使用伪索引，无法有效学习物品表示
   - 完整实现需要RQ-VAE预训练

### 关键发现

- **模型规模影响**: TinyLlama (1.1B) 在开放式生成推荐任务上表现有限
- **任务设计影响**: 候选集推荐(S-DPO)比开放式生成(BIGRec)更适合小模型
- **传统方法有效**: HSTU作为专用序列推荐模型，在中小规模数据上仍然有效
- **索引质量关键**: LCRec的效果高度依赖VQ索引质量

### 建议

1. 对于生产环境，建议使用HSTU或类似的专用推荐模型
2. LLM推荐需要更大的基础模型(7B+)
3. LCRec需要完整的RQ-VAE训练流程

---

*报告生成时间: 2026-01-28*
*训练设备: 2x NVIDIA RTX 4090*
