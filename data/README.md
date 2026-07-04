# GraphRAGent-WM 数据说明

## corpus/

| 文件 | 说明 |
|------|------|
| `reading_states.json` | 186 个章节级读者知识状态序列（4 维向量：角色理解、文化图式、边界强度、叙事把握） |
| `qa_pairs.json` | 54 组角色相关问答对 |
| `corpus_stats.json` | 语料统计元信息 |

## results/

| 文件 | 说明 |
|------|------|
| `wm_experiment_results.json` | Static GraphRAG vs GraphRAGent-WM 对照实验完整结果 |
| `checkpoints/reading_world_model.pt` | LSTM 阅读世界模型权重 |
| `checkpoints/train_meta.json` | 训练超参与验证指标 |

## logs/

各步骤运行日志（`step1.log`、`step2.log`、`step3.log`）。

## 数据来源

- 小说文本：Gutenberg Project 公版资源
- 状态标注：章节文本特征 + 专家规则模拟（详见论文 §5.7）
- 实验服务器：`server@100.75.203.102`，数据路径 `/data/workspace/graphragent-wm/`