# 复现实验指南

## 1. 从已有记录核对报告

在仓库根目录执行以下命令。该步骤只读取 results 和 configs 中的文件，使用 Python 标准库，不触发训练。

```bash
python scripts/verify_results.py
python -m repro plan --group pilot
```

脚本检查逐项记录、相对降幅及汇总结果之间的一致性。重新从模型输出计算预测误差需要重新生成权重和预测，见下文。所有幅度均为相对百分数，每组先按相同种子配对，再按种子、任务依次等权平均。一个任务由数据集和预测长度共同确定。

## 2. 准备数据和运行环境

本地 CPU 测试使用 Python 3.10 与 PyTorch 2.6.0。正式训练使用 Linux、Python 3.12.3、PyTorch 2.12.1+cu130、CUDA 13.0、单张 RTX 6000D、FP32 和 0 个数据加载子进程。依赖文件给出版本范围。使用其他硬件或依赖版本可能改变数值结果。建议使用独立虚拟环境，另需安装 `curl`。

```bash
python -m venv .venv
source .venv/bin/activate
# GPU 训练请先安装与驱动兼容的 CUDA 版 PyTorch
python -m pip install -r requirements.txt
python -m repro fetch
python -m repro verify
python -m unittest discover -s tests -v
python -m repro check --forward
```

Windows PowerShell 激活命令为 `.\.venv\Scripts\Activate.ps1`。数据检查和单元测试可在 CPU 完成。`fetch` 从 [资源清单](../configs/assets.json) 中的源站获取两版论文、指定提交的作者代码、15 套数据，以及完成 DE 电价文件的列重排。已有文件会校验字节数和 SHA-256。若下载被源站限制，可将对应原件放在清单指定路径，随后重跑 `fetch`。不要把登录页面当作 PDF 保存，或跳过校验。

[数据清单](../results/reproduction/datasets.csv) 记录通道、采样时间和目标。ETT 使用原实现的固定时间边界，其他 CSV 依次按约 70%、10%、20% 分段。PEMS 依次按 60%、20%、20% 分段且段内滑窗。训练段用于拟合数据集级标准化参数。MS 预测最后一列，M 预测所有列。原模型只读历史输入。全部误差沿用作者数据集标准化后的尺度。

## 3. 首轮训练

| 组别 | 数量 | 设置 |
|---|---:|---|
| T2 / T3 / T4 / T5 | 28 / 12 / 28 / 16 | 标准单目标、环境与作物、多目标、PEMS |
| T6 / T7 / F7 | 16 / 24 / 20 | 512 步历史、分支消融、Weather 历史长度曲线 |
| A9 / F6 | 48 / 1 | 激活函数、DE 近似设置 |
| R | 36 | 三个数据集、两个跨度、三个种子、两种训练方式 |
| profile | 10 | 独立的设备驻留批次训练步测速 |

单项预览可使用 `python -m repro run --ids T2-01`。若只需复现一个任务，可在该命令末尾加 `--execute`。后续完整校正流程依赖队列写出的检查点哈希，完整流程请从没有 runs 输出的新副本直接执行下列命令。测速可选。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m repro profile --execute
python scripts/train_queue.py --execute
python scripts/analyze_delay.py --probe-val
python scripts/level_design.py
```

单卡队列使用 Linux 文件锁，依次运行 229 项任务并生成 `artifacts/training/events.jsonl`。检查点和逐轮记录在 `runs/<编号>/`，主表在 `artifacts/reports/`。单项入口与队列请勿混用已有结果目录。公开版的验证诊断直接读取训练事件中的权重哈希，省去原项目跨机器同步步骤。

## 4. 迟报干预和均值校正

历史 96 步，随机一半外生通道的最新 0、12、24、48 步重复最后一次可见值，保持目标历史完整。常规训练和增强训练分别配对比较同一检查点在投影衰减开关下的表现。24 步迟报时衰减系数为 0.5。

后续各版先固定主干，在原验证段拟合校正器。原测试段已经用于开发，小时 ETT 的额外留出标签范围为 [14400, 17420)。校正量加到预测区间的每个点。目标周差版本只拟合一个无截距的岭回归系数，使用过去 96 步和一周的均值差，按校准段均方根缩放并裁剪到 [−3, 3]，正则强度为 1。它不改变曲线的一阶差分。

先复用 18 个常规训练模型，并为 ETTh2 补训 6 个主干。以下命令在第 3 节的同一副本内执行。

```bash
python scripts/level_bases.py --execute
python scripts/level_cache.py --execute
python scripts/level_eval.py fit-dev --execute
python scripts/level_eval.py development --execute
python scripts/level_local.py fit-dev --execute
python scripts/level_local.py development --execute
python scripts/level_support.py development --execute
python scripts/level_blend.py development --execute
python scripts/level_cache.py --part new-calibration --execute
python scripts/level_eval.py fit --execute
python scripts/level_local.py fit --execute
python scripts/level_freeze.py --execute
```

冻结后不再更改参数，继续做时间外验证与补充对照。

```bash
python scripts/level_cache.py --part confirmation --execute --release-holdout
python scripts/level_eval.py confirmation --execute
python scripts/level_local.py confirmation --execute
python scripts/level_support.py confirmation --execute
python scripts/level_blend.py confirmation --execute
python scripts/level_transfer.py --execute
python scripts/level_week.py --execute
python scripts/level_report.py
python scripts/plot_levels.py
```

后续结果在 `runs_level_v2/` 和 `artifacts/level_experiments/`。绘制中文图例时建议安装 Noto Sans CJK SC 或微软雅黑。results 中保留原实验的选定指标和冻结清单，不会因重新运行而被覆盖。原始冻结清单中也记录了未分发的权重和数据的哈希，新实验会自行生成清单。

## 5. 对照的解释

- 原定主比较为 `age`，开发后选定的修订候选为 `blend`，两者均未满足[预设条件](../configs/level_confirmation.json)。`week_target` 是探索性对照。
- [补充方案](../configs/level_week_test.json) 比较只用 96 步的校正和同样读取 168 步目标历史的固定、学习系数。Electricity 与 Traffic 的主比较平均改善 0.516%，但 Electricity 平均退化 0.081%。
- ETT 小时版和分钟版在对应整点共享目标序列，迁移对照未提供独立站点证据。重复滑窗及共享种子数据也不应作为独立重复用于显著性宣称。
