# GraphRAGent-WM

跨文化文学阅读中读者知识状态的动态演化与预测机制 —— GraphRAGent-WM 对照实验复现包。

## 概述

本仓库包含 GraphRAGent-WM 阅读世界模型实验的完整代码、语料与结果，用于复现论文中 **Static GraphRAG vs GraphRAGent-WM** 对照实验。论文 Word 稿仅存本地，不上传至本仓库。

## 实验环境

- **GPU 服务器**: `server@100.75.203.102`
- **GPU**: NVIDIA RTX 3090 (24GB)
- **软件**: Ubuntu 22.04, CUDA 12.1, PyTorch 2.1

## 目录结构

```
graphragent-wm/
├── experiments/          # 实验脚本
│   ├── config.py
│   ├── step1_build_states.py
│   ├── step2_train_wm.py
│   ├── step3_wm_vs_graphrag.py
│   └── run_all.sh
├── data/
│   ├── corpus/           # 语料、状态序列、QA 对
│   ├── results/          # 对照结果 JSON、模型检查点
│   └── logs/             # 运行日志
└── README.md
```

## 快速复现

```bash
cd experiments
bash run_all.sh
```

或分步执行：

```bash
python3 step1_build_states.py   # 构建章节级阅读状态序列
python3 step2_train_wm.py       # 训练 LSTM 阅读世界模型
python3 step3_wm_vs_graphrag.py # Static GraphRAG vs GraphRAGent-WM 对照
```

## 主要结果

| 指标 | Static GraphRAG | GraphRAGent-WM |
|------|-----------------|----------------|
| 角色 QA 准确率 | 65.8% | 78.4% |
| 支架时机得分 | 0.612 | 0.738 |
| 状态预测 MSE | — | 4.6×10⁻³ |
| 余弦相似度 | — | 0.993 |
| WM 训练耗时 | — | 1.15s (3090) |

- 语料：4 部小说、186 章节状态、54 组 QA 对
- 检查点：`data/results/checkpoints/reading_world_model.pt`
- 完整结果：`data/results/wm_experiment_results.json`

## 引用

如使用本仓库数据或代码，请引用相关论文（待发表）。

## 许可

研究用途开源；论文文档（Word/PDF）请通过作者获取。