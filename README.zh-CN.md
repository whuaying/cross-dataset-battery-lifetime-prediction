# 跨数据集电池寿命预测（cross-dataset-battery-lifetime-prediction）

> 面向跨数据源泛化的电池寿命（EOL/RUL）地标生存分析与目标域再校准研究复现仓库。
>
> 对应 Applied Energy 论文 v4 复现稿（v4 release candidate，2026-09-30）；**论文在投，尚未分配 DOI**。

## 一句话说明

在 MIT、NASA、CALCE、XJTU、TJU、HUST 六个公开电池数据源上，用统一的地标（landmark）生存建模协议做“留出整个数据源”的外部测试，并系统检验终点定义、时间网格、随机种子、源域修正和目标域少量标签再校准对结论的影响，给出模型跨源适用边界，而不是只报单一数据集上的最高分。

## 解决什么问题

- 电池寿命模型常在同分布划分下表现良好，但换到另一批实验条件（材料、工况、采样制度、终点定义）后显著退化。
- 不同数据源支持的预测时间窗、事件数和删失比例差异很大，直接比较平均误差会产生“共同队列”和“时间网格”不可比问题。
- 本仓库把协议、预算、种子、先验选择、再校准标签预算和引用元数据审计全部固化为脚本与机器可读结果，便于复核“结论在什么预算和队列下成立”。

## 数据来源

仓库**不分发原始数据**，请按各提供方条款自行下载：

- MIT/Severson：[Nature Energy, DOI 10.1038/s41560-019-0356-8](https://doi.org/10.1038/s41560-019-0356-8)
- NASA PCoE：[NASA Open Data](https://data.nasa.gov/dataset/prognostics-in-battery-health-management)
- CALCE CS2/CX2/K2：[CALCE Battery Data Archive](https://web.calce.umd.edu/batteries/data/)
- XJTU / TJU / HUST：出处与引用见论文 `AE_paper_elsarticle_v4.tex` 与 `paper/AE论文_Supplementary_v4.md`。

`data/derived/` 仅包含聚合指标、协议 JSON、引用审计表和清单哈希；行级预测、拟合缓存与原始归档不在发布范围内。

## 方法与流程

`rebuild_v4/` 按编号组织：

1. `00_protocol_and_budget.py`：统一协议、时间网格与标签预算。
2. `01_residual_survival_benchmark.py`、`01b_aft_seed_sensitivity.py`：KM、Cox、RSF、XGB-AFT、对数正态 AFT 等模型基准与种子敏感性。
3. `02_target_recalibration.py`、`02a_select_shift_prior.py`、`02b_recalibration_seed_budget.py`：目标域再校准、偏移先验选择与标签预算实验。
4. `03_validate_v4.py`、`07_verify_claims_and_manifest.py`：结果校验、声明核对与产物清单。
5. `04_endpoint_model_sensitivity.py`、`08*`：终点定义敏感性、域内事件回归、证据敏感性与协议迁移。
6. `05_source_correction_ablation.py`：源域修正消融。
7. `06_make_figures.py`、`11_make_graphical_abstract.py`：论文图表与图文摘要。

评价量包括 Harrell C-index、网格积分 Brier 分数（IBS）、事件中位数百分比误差（MEDAPE）等；具体定义、支持的时间窗和事件数见 `data/derived/benchmark_metrics.csv`、`endpoint_model_metrics.csv` 与补充材料。

## 结果怎么读（避免误读）

- 各数据源可支持的时间窗不同：例如 NASA 在该协议下只有一个可评分时间窗，CALCE 在 cycle 100 时仅 9 只合格电池；小样本指标方差大，不能与百级细胞数据集直接排名。
- 跨源留出时部分模型在 XJTU/TJU 等域的 C-index 可能低于 0.5（见 `benchmark_metrics.csv`），这正是“跨源泛化不稳定”的证据，而非脚本错误；论文结论应表述为**适用边界与再校准价值**，不得只挑选表现好的域。
- 终点敏感性实验比较的是不同 EOL 代理定义下的**稳定性**，不是同一终点上的精度提升（结果表 note 列已明确标注）。

## 目录结构

```text
AE_paper_elsarticle_v4.tex   论文 LaTeX 源文件（根目录编译）
paper/                       论文 PDF 与补充材料 S1
figures_v4/                  主图、附图与图文摘要（PDF/PNG）
rebuild_v4/                  可复现实验与出图脚本
data/derived/                聚合指标、协议、引用审计与清单
```

## 复现说明

1. Python 3.11 环境，按脚本头部说明安装依赖（如 numpy/pandas/scikit-learn/lifelines 等，以实际 import 为准；建议后续补 `requirements.txt` 锁定版本）。
2. 按 `rebuild_v4/00` 到 `11` 的编号顺序运行；依赖原始数据的脚本需先按论文补充材料放置本地数据路径。
3. 仅复核聚合结果与图表时，可直接使用 `data/derived/` 与 `figures_v4/`，无需原始归档。
4. 复现限制：完整“原始归档→模型拟合”链路依赖各数据源访问权限与本地审计输入；仓库不保证在缺少原始数据时重建行级预测。

## 许可与声明

- 本仓库原创代码与文档采用 MIT License（见 `LICENSE`）；第三方数据、商标与提供方材料沿用各自条款。
- 结果为回顾性、探索性分析，不构成物理失效证明、Pack 级可靠性结论或运维收益承诺。
- 作者、基金、贡献分工与仓库 DOI 等元数据在投稿前最终确认。

## 待补充（提交前自查）

- [ ] 增加 `requirements.txt` / `environment.yml` 与一键运行说明。
- [ ] 在 README 顶部放图文摘要 `figures_v4/graphical_abstract_v4.png`。
- [ ] 为六个数据源各补一句“样本量/事件数/支持时间窗”的中文表格（可由 `benchmark_metrics.csv` 聚合）。
- [ ] 论文录用状态或 DOI 确定后更新本文件。
