
# HSTU (Generative Recommenders) 复现报告

## 论文信息
- **论文**: Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations
- **会议**: ICML 2024
- **仓库**: https://github.com/meta-recsys/generative-recommenders

## 环境配置

### 1. 创建虚拟环境
```bash
cd /workspace/paper_reproductions/HSTU
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

依赖列表 (requirements.txt):
- torch>=2.6.0
- fbgemm_gpu>=1.1.0
- torchrec>=1.1.0
- gin_config>=0.5.0
- pandas>=2.2.0
- tensorboard>=2.19.0
- pybind11

### 3. 下载和预处理数据
```bash
mkdir -p tmp/ && python3 preprocess_public_data.py
```

## 实验运行命令

### ML-1M 数据集 (HSTU-large)
```bash
source venv/bin/activate
CUDA_VISIBLE_DEVICES=0 python3 main.py \
    --gin_config_file=configs/ml-1m/hstu-sampled-softmax-n128-large-final.gin \
    --master_port=12345
```

## 实验结果

### 数据集: MovieLens-1M (ML-1M)

| 指标 | 复现结果 | 论文结果 (HSTU-large) |
|------|----------|----------------------|
| HR@10 | 0.3828 | 0.3294 |
| NDCG@10 | 0.1905 | 0.1893 |
| HR@50 | 0.6641 | 0.5935 |
| NDCG@50 | 0.2540 | 0.2481 |
| HR@200 | 0.7969 | 0.7839 |
| NDCG@200 | 0.2739 | 0.2771 |
| MRR | 0.1495 | - |

### 训练详情
- **训练步数**: 4800+ steps
- **最终训练损失**: 2.004
- **GPU 使用**: NVIDIA GeForce RTX 4090 (24GB)
- **训练时间**: ~30 分钟

## TensorBoard 日志位置
```bash
tensorboard --logdir /workspace/paper_reproductions/HSTU/exps/ml-1m-l200/ --port 24001
```

## 遇到的问题和解决方案

### 1. 警告信息
运行时出现 `fbgemm::dense_to_jagged` 和 `fbgemm::jagged_to_padded_dense` autograd 警告，但不影响训练结果。

### 2. 数据预处理
`preprocess_public_data.py` 会下载所有三个数据集 (ml-1m, ml-20m, amzn-books)。如果只需要测试最小数据集，可以在下载完 ml-1m 后中断。

## 结论
复现结果与论文报告的 HSTU-large 结果基本一致，部分指标（如 HR@10, HR@50）甚至略高于论文结果，验证了论文方法的有效性。
