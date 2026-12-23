# XLinear 复现与改进

**外生观测迟报下 XLinear 的敏感性分析与预测均值校正**

本仓库复现 Chen 等发表于 AAAI 2026 的 XLinear，进一步检验两个问题。部分外生传感器迟报时，降低过时观测的权重是否有效？冻结原模型后，能否用目标序列近期均值与周均值之差修正整段预测？

[原论文](https://doi.org/10.1609/aaai.v40i24.39121) · [扩展版及附录](https://arxiv.org/abs/2601.09237) · [作者实现](https://github.com/Zaiwen/XLinear/tree/8398e656e945da84a79e8b2f64af8f3f68842e19) · [复现指南](docs/reproduce.md) · [实测记录](results) · [MIT 许可证](LICENSE)

## 快速核对

只需 Git 和 Python 3.10 以上版本。下列命令离线核对已发布的实验表，并预览五个代表性配置。无需安装 PyTorch 或下载训练数据。

```bash
git clone https://github.com/cz0211wyx/XLinear-Reproduction.git
cd XLinear-Reproduction
python scripts/verify_results.py
python -m repro plan --group pilot
```

[复核脚本](scripts/verify_results.py) 比对 229 项首轮实测记录和配置清单，重算成对误差变化，并用 2,104 条校正结果核对 164 组汇总值。完整训练的环境准备、数据校验与运行顺序见[复现指南](docs/reproduce.md)。

## 核心结果

| 实验 | 结果 | 统计范围 |
|---|---|---|
| 原论文表 2–5 | 80/84 组满足核查容差 | 每项同时核对 MSE、MAE |
| 包含长历史、分支消融与门激活 | 168/172 组满足容差 | 包含上面的 84 组 |
| 迟报通道投影减半 | MSE 降幅 −0.00255% | 24 步迟报，7/18 个配对改善 |
| 显式时长校正，原定主比较 | MSE 降幅 −0.447% | 两套小时 ETT 的留出段 |
| 等权组合，开发后锁定 | MSE 降幅 −1.206% | 相同留出段 |
| 目标周均值校正，探索性 | MSE 降幅 +2.976%，MAE 降幅 +1.174% | 相同留出段，11/12 个配对改善 |

**如何解读。** 正降幅表示误差减小。对照共享模型、起点和遮挡位置。按每个种子的相对降幅先在任务内平均，再将任务等权平均。周均值校正额外使用目标历史，在无迟报时也有近乎相同的收益。显式时长方案和等权组合均未通过预设检验。单种子同历史长度补充对照也未满足两个数据集均有正收益的要求。

![各版校正在开发、留出与迁移阶段的实测结果](results/calibration/levels.png)

论文结果的工程核查容差为 `max(0.001, 0.05 × |论文值|)`，没有统计等价的含义。四个超出容差的结果均保留在表中，集中在 PEMS03、PEMS07 的 48、96 步预测，见 [CPU 复核记录](results/reproduction/audit.csv)。DE 使用近似设置。未复现需申请的 GTD 数据或其他论文基线。

## 从实验定位到代码

| 实验 | 主要实现 | 结果 |
|---|---|---|
| XLinear 训练、测试、消融、测速 | [配置清单](configs/experiments.json)、[训练与评价](repro/engine.py) | [逐项比较](results/reproduction/metrics.csv)、[性能](results/reproduction/profiles.csv) |
| 外生迟报模拟、成对干预 | [遮挡和衰减](repro/model.py)、[验证诊断](scripts/analyze_delay.py) | [逐种子配对](results/delay/paired_effects.csv)、[响应强度](results/delay/val_probe.csv) |
| 可见均值与显式时长 | [特征](scripts/level_design.py)、[岭回归](scripts/level_eval.py) | [预设检验](configs/level_confirmation.json)、[冻结记录](results/calibration/freeze.json) |
| 周均值校正、回退与组合 | [周差](scripts/level_local.py)、[收缩](scripts/level_support.py)、[组合](scripts/level_blend.py) | [按任务](results/calibration/tasks.csv)、[分阶段](results/calibration/summary.csv) |
| 跨频率与同历史长度检验 | [迁移](scripts/level_transfer.py)、[固定系数对照](scripts/level_week.py) | [逐项实测](results/calibration/all_scores.csv)、[分块结果](results/calibration/time_blocks.csv) |

## 来源和许可

Chen X, Jin H, Huang Y, Feng Z. *XLinear: A Lightweight and Accurate MLP-Based Model for Long-Term Time Series Forecasting with Exogenous Inputs*. AAAI 2026, 40(24), 20325–20335. [DOI 10.1609/aaai.v40i24.39121](https://doi.org/10.1609/aaai.v40i24.39121).

本仓库为独立课程复现项目，保留作者署名。原模型、数据加载器和辅助函数按提交 `8398e656e945` 获取。新增的复现程序、迟报与校正实验代码按 [MIT](LICENSE) 开源。论文和数据由各自来源提供，使用时请遵循相应条款。仓库仅提供获取清单、代码及实验统计，不包含原始序列和模型权重。
