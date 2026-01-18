# skeval

面向传统机器学习研究的实验与评估代码框架，提供可定制、可复现、结构清晰的评估流程，用于算法对比、消融实验与结果分析。

强调：

* 明确区分 **通用评估逻辑** 与 **具体模型实现**
* 支持可配置、可扩展的实验调度流程
* 适合科研场景下的大量实验组织与复现

---

## 结构

```
skeval/
├── common/          # 通用评估与工具
├── models/          # 模型与融合方法实现
├── scripts/         # 实验入口脚本
├── data/            # 数据集与数据说明
├── ref/             # 参考资料与补充文档
├── experiments/     # 实验定义
└── pyproject.toml   # 项目配置与依赖定义
```

---

## common/

`common/` 用于存放**具体算法无关**的通用组件，是整个评估框架的基础设施层。

主要包含：

* **评估流程调度**（`eval.py`）
  定义统一的实验执行逻辑，如多轮、多折交叉验证、并行执行等。
* **指标计算**（`metrics.py`）
  封装常用评价指标，避免在实验脚本中重复实现。
* **结果可视化**（`visualize.py`）
  用于生成曲线、对比图等分析结果。
* **数据集处理**（`dataset.py`）
  统一数据加载、切分与预处理接口。
* **日志与结果记录**（`logger.py`）
* **命令行接口**（`cli.py`）
  用于组织实验执行方式与参数控制。

> 设计原则：
> **凡是可以被多个算法、多个实验复用的逻辑，都应放在 `common/` 中。**
> 如果某个功能依赖具体模型结构或算法假设，应放入 `models/`。

详见：[common/README.md](common/README.md)

---

## models/

`models/` 用于存放**模型相关实现**，包括单模型封装与多模型融合方法。

通常包含：

* 模型类型与接口协议定义（`types.py`）
* 自定义模型的统一封装
* 多模型集成、融合或优化策略

该目录只关注**模型本身的行为与结构**，不涉及实验流程调度。

详见：[models/README.md](models/README.md)

---

## scripts/

`scripts/` 用于存放**具体实验脚本**，是连接 `common/` 与 `models/` 的执行入口。

特点：

* 每个脚本通常对应一个实验或一组实验配置
* 通过调用评估器来完成完整实验流程
* 不在此处实现底层逻辑，只做“实验组装”

详见：[scripts/README.md](scripts/README.md)

---

## data/

`data/` 用于存放数据集文件及其说明文档。

详见：[data/README.md](data/README.md)

---

## ref/

`ref/` 用于存放参考资料，如：

* 相关论文
* 实验设定说明
* 设计决策记录

详见：[ref/README.md](ref/README.md)

---

## experiments/

`experiments/` 目录用于存放**具体实验定义文件**，每个文件描述一个实验配置。

实验文件通常包含：

* 评估器实例化
* 相关参数设置

详见：[experiments/README.md](experiments/README.md)

---

## 环境配置

### Python 与依赖管理

* Python 版本：`>=3.9,<3.10`
* 依赖管理工具：[`uv`](https://github.com/astral-sh/uv)

---

### 初始化环境

```bash
# 安装 uv（如尚未安装）

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 克隆项目
git clone https://github.com/your-org/skeval.git
cd skeval

# 安装基础依赖
uv sync

# 安装开发依赖
uv sync --group dev

# 安装评估相关依赖
uv sync --group eval

# 安装全部依赖
uv sync --all-groups
```

---

### 依赖管理示例

```bash
# 添加运行时依赖
uv add numpy

# 添加开发依赖
uv add --group dev pytest

# 移除依赖
uv remove pandas

# 升级并同步依赖
uv lock --upgrade
uv sync
```

---

## 快速开始

### 运行实验

```bash
# 运行单个实验
uv run python scripts/eval.py experiments/rf_experiment.py

# 运行多个实验
uv run python scripts/eval.py experiments/*.py

# 并行运行实验
uv run python scripts/eval.py experiments/*.py --parallel

# 仅验证配置，不实际运行
uv run python scripts/eval.py experiments/rf_experiment.py --dry-run
```

---

### 定义一个实验

```python
# experiments/rf_experiment.py
from sklearn.ensemble import RandomForestClassifier
from common.eval import StandardEvaluator

__evaluator__ = StandardEvaluator(
    dataset="data/dataset.joblib",
    estimator=RandomForestClassifier(n_estimators=100),
    n_rounds=5,
    n_folds=5,
)
```

实验脚本通过暴露 `__evaluator__` 对象，交由统一入口调度执行。

---

### 自定义评估器

```python
from common.eval import BaseEvaluator


class MyEvaluator(BaseEvaluator):
    def __init__(self, data_path: str, **kwargs):
        super().__init__(**kwargs)
        self.data_path = data_path

    @property
    def algorithm_name(self) -> str:
        return "MyAlgorithm"

    def load_data(self):
        # 自定义数据加载逻辑
        ...
        return X, y

    def create_model(self):
        # 自定义模型构建
        return MyModel()
```

自定义评估器适用于以下场景：

* 非标准数据格式
* 特殊训练流程
* 与通用评估流程不完全一致的算法
