# skeval

传统机器学习实验Codebase，提供高度可定制评估流程。

## 目录结构

```
skeval/
├── common/          # 公用模块
├── models/          # 模型定义
├── scripts/         # 实验脚本
├── data/            # 数据集
├── ref/             # 参考资料
└── pyproject.toml   # 项目配置
```

### `common/`

公用模块，与具体算法无关。提供：

- 评估流程调度（`eval.py`）
- 指标计算（`metrics.py`）
- 可视化（`visualize.py`）
- 数据集处理（`dataset.py`）
- 日志记录（`logger.py`）
- 命令行界面（`cli.py`）

新增模块需评估其通用性。如需实现特定算法的融合或优化逻辑，应置于 `models/`。

见 [common/README.md](common/README.md)。

### `models/`

模型定义与实现。包含：

- 类型协议（`types.py`）
- 单模型封装
- 多模型融合

见 [models/README.md](models/README.md)。

### `scripts/`

实验脚本与工具脚本。调用 `common/` 和 `models/` 实现具体任务。

见 [scripts/README.md](scripts/README.md)。

### data/

数据集存放目录。

见 [data/README.md](data/README.md)。

### `ref/`

参考资料与文档。

见 [ref/README.md](ref/README.md)。

## 环境配置

### 依赖

- Python 3.9（`>=3.9,<3.10`）
- 依赖管理：[uv](https://github.com/astral-sh/uv)

### 初始化

```bash
# 安装 uv（如未安装）
# On macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 克隆项目
git clone https://github.com/your-org/skeval.git
cd skeval

# 初始化环境并安装依赖
uv sync

# 安装开发依赖
uv sync --group dev

# 安装评估依赖
uv sync --group eval

# 安装全部依赖
uv sync --all-groups
```

### 依赖管理

```bash
# 添加依赖
uv add numpy

# 添加开发依赖
uv add --group dev pytest

# 移除依赖
uv remove pandas

# 更新依赖
uv lock --upgrade
uv sync
```

## 快速开始

### 运行实验

```bash
# 单个实验
uv run python scripts/eval.py experiments/rf_experiment.py

# 多个实验
uv run python scripts/eval.py experiments/*.py

# 并行运行
uv run python scripts/eval.py experiments/*.py --parallel

# 验证配置（不运行）
uv run python scripts/eval.py experiments/rf_experiment.py --dry-run
```

### 定义实验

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
        # 自定义数据加载
        ...
        return X, y

    def create_model(self):
        # 自定义模型创建
        return MyModel()
```
