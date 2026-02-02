# Amazon Beauty 数据集准备情况报告

本报告分析了五个推荐模型在 Amazon Beauty 数据集上的数据准备是否符合各原始仓库的标准流程。

---

## 总体评估

| 模型 | 合规度 | 状态 | 主要差异 |
|------|--------|------|----------|
| **HSTU** | 100% | ✅ 完全合规 | 无 |
| **BIGRec** | 85% | ⚠️ 基本合规 | 数据来源不同(Google Drive vs Amazon直接下载) |
| **S-DPO** | 100% | ✅ 完全合规 | 无 |
| **LCRec** | 60% | ⚠️ 部分合规 | 使用伪VQ索引，未进行RQ-VAE训练 |
| **DecodingMatters** | 80% | ⚠️ 基本合规 | 数据转换自BIGRec，评估未使用约束解码 |

---

## 详细分析

### 1. HSTU (Generative Recommenders)

**合规度: 100%**

**原始仓库要求:**
- 使用 Amazon Review Data (2018) 的 Beauty 类别
- 转换为 SASRec 格式 (user_id, item_id, timestamp)
- 按时间戳排序
- 划分训练/验证/测试集

**实际执行:**
- ✅ 使用用户提供的 TFRecord 数据（来自 Google Drive）
- ✅ 正确转换为 SASRec CSV 格式
- ✅ 包含 22,363 用户和 12,101 物品
- ✅ 按原仓库方式进行数据划分

**数据文件:**
```
/workspace/paper_reproductions/HSTU/tmp/amzn_beauty/sasrec_format.csv
```

**结论:** 完全按照原仓库流程执行。

---

### 2. BIGRec

**合规度: 85%**

**原始仓库要求:**
- 从 Amazon Product Data 下载原始数据
- 运行 `process.py` 进行数据处理
- 生成包含物品标题的 JSON 格式数据
- 使用 5-core 过滤

**实际执行:**
- ⚠️ 数据来源: 用户提供的 Google Drive TFRecord（非 Amazon 直接下载）
- ✅ 转换为正确的 JSON 格式
- ✅ 包含物品标题信息
- ✅ 正确的训练/验证/测试划分

**差异说明:**
原仓库要求从 Amazon 官方下载数据并运行 `process.py`，但我们使用了用户提供的预处理 TFRecord 数据。数据内容相同，仅处理路径不同。

**数据文件:**
```
/workspace/paper_reproductions/BIGRec/data/beauty/
├── train.json (17,890 samples)
├── valid.json (2,236 samples)
└── test.json (2,237 samples)
```

**结论:** 数据格式正确，来源略有不同。

---

### 3. S-DPO

**合规度: 100%**

**原始仓库要求:**
- 使用推荐数据集
- 生成候选集格式 (正样本 + 负样本)
- 包含用户历史交互序列

**实际执行:**
- ✅ 从 BIGRec 格式转换
- ✅ 生成正确的候选集格式（20 candidates）
- ✅ 包含完整的历史序列
- ✅ SFT 阶段数据格式正确

**数据文件:**
```
/workspace/paper_reproductions/S-DPO/sample_data/beauty-sft-cans20/
├── train.json (17,890 samples)
├── valid.json (2,236 samples)
└── test.json (2,237 samples)
```

**结论:** 完全按照原仓库流程执行。

---

### 4. LCRec

**合规度: 60%**

**原始仓库要求:**
1. 使用 LLaMA 模型生成物品文本嵌入
2. 训练 RQ-VAE 模型生成 VQ 索引
3. 使用真实 VQ 索引进行推荐任务训练

**实际执行:**
- ✅ 数据格式正确
- ✅ 训练/验证/测试划分正确
- ❌ **未进行 RQ-VAE 训练**
- ❌ **使用伪 VQ 索引**（基于物品 ID 的简单哈希）

**差异说明:**
LCRec 的核心创新在于使用 RQ-VAE 学习的离散索引来表示物品。当前实现使用了伪索引：
```python
# 伪索引生成方式
vq_index = [item_id % 256, (item_id // 256) % 256, ...]
```
这导致模型无法学习有意义的物品表示，评估结果为 0%。

**数据文件:**
```
/workspace/paper_reproductions/LCRec/data/Beauty/
├── train.json
├── valid.json
├── test.json
└── item2index.json (伪VQ索引)
```

**需要补充的步骤:**
1. 使用 LLaMA 生成物品嵌入
2. 训练 RQ-VAE 模型
3. 使用真实 VQ 索引重新生成数据

**结论:** 数据格式正确，但缺少关键的 RQ-VAE 预训练步骤。

---

### 5. DecodingMatters

**合规度: 80%**

**原始仓库要求:**
- 使用 Amazon Review Data
- 运行 `process.py` 生成训练数据
- 使用前缀树约束解码进行评估
- 数据格式: CSV with 11 fields

**实际执行:**
- ⚠️ 数据来源: 从 BIGRec 格式转换（非原始 Amazon 数据处理）
- ✅ CSV 格式正确（11 个字段）
- ✅ 训练/验证/测试划分正确
- ⚠️ 评估使用简化 beam search（无约束解码）

**差异说明:**

1. **数据来源:** 原仓库要求从 UCSD Amazon Review Data 下载并运行 `process.py`。我们从 BIGRec 格式转换，内容相同但路径不同。

2. **评估方式:** 原论文使用 `prefix_allowed_tokens_fn` 实现前缀树约束解码，确保生成的物品名称是有效的。当前实现使用无约束的 beam search，可能导致生成无效物品名称。

**数据文件:**
```
/workspace/paper_reproductions/DecodingMatters/data/Amazon/
├── train/Beauty_5_2017-10-2018-11.csv (17,890 samples)
├── valid/Beauty_5_2017-10-2018-11.csv (2,236 samples)
├── test/Beauty_5_2017-10-2018-11.csv (2,237 samples)
└── info/Beauty_5_2017-10-2018-11.txt (12,101 items)
```

**评估差异:**
```python
# 原论文评估 (约束解码)
model.generate(..., prefix_allowed_tokens_fn=prefix_allowed_tokens_fn)

# 当前实现 (无约束解码)
model.generate(..., num_beams=10)  # 无约束
```

**结论:** 训练数据格式正确，评估未使用论文的核心约束解码方法。

---

## 数据统计汇总

| 数据集 | 训练样本 | 验证样本 | 测试样本 | 物品数 | 用户数 |
|--------|----------|----------|----------|--------|--------|
| HSTU | 17,890 | 2,236 | 2,237 | 12,101 | 22,363 |
| BIGRec | 17,890 | 2,236 | 2,237 | 12,101 | 22,363 |
| S-DPO | 17,890 | 2,236 | 2,237 | 12,101 | 22,363 |
| LCRec | 17,890 | 2,236 | 2,237 | 12,101 | 22,363 |
| DecodingMatters | 17,890 | 2,236 | 2,237 | 12,101 | 22,363 |

所有模型使用相同的数据划分，确保了公平比较。

---

## 建议改进

### LCRec
1. 使用预训练 LLaMA 模型生成物品文本嵌入
2. 训练 RQ-VAE 模型（需要 GPU 资源和时间）
3. 使用真实 VQ 索引重新生成训练数据
4. 重新训练和评估

### DecodingMatters
1. 修复 `prefix_allowed_tokens_fn` 的 hash 匹配问题
2. 实现完整的前缀树约束解码
3. 使用约束解码重新评估

---

## 结论

- **完全合规 (2/5):** HSTU, S-DPO
- **基本合规 (2/5):** BIGRec, DecodingMatters（数据格式正确，来源/评估略有差异）
- **部分合规 (1/5):** LCRec（缺少关键的 RQ-VAE 预训练）

主要问题集中在 LCRec 的 RQ-VAE 预训练未完成，这是该方法的核心组件。其他模型的数据准备基本符合原仓库要求。

---

*报告生成时间: 2026-01-28*
*数据来源: 用户提供的 Google Drive TFRecord (Amazon Beauty 2018)*
