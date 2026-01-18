# scripts

`scripts/` 目录用于存放**实验入口脚本与辅助工具脚本**，负责将评估配置加载为可执行实验，并调用统一的评估流程完成实验运行。

通常不包含核心算法逻辑，而作为 **common / models 层之上的执行入口**。

---

## 目录结构

```
scripts/
└── eval.py    # 实验评估主入口脚本
```

---

## 脚本说明

### eval.py

`eval.py` 是实验评估的统一运行入口，用于：

* 从指定的 Python 模块中加载评估器对象
* 校验实验配置的完整性与合法性
* 按配置执行评估流程（支持串行或并行）
* 输出并记录实验结果

---

### 使用方法

```bash
# 运行单个实验
python scripts/eval.py experiments/rf_experiment.py

# 运行多个实验
python scripts/eval.py exp1.py exp2.py exp3.py

# 并行运行多个实验
python scripts/eval.py experiments/*.py --parallel

# 仅验证配置，不实际执行
python scripts/eval.py experiments/rf_experiment.py --dry-run

# 输出更详细的运行信息
python scripts/eval.py experiments/rf_experiment.py --verbose
```

---

### 命令行参数说明

| 参数               | 说明                         |
|------------------|----------------------------|
| `MODULE`         | 评估器模块路径（必需，可指定多个）          |
| `--varname NAME` | 评估器变量名（默认：`__evaluator__`） |
| `-v, --verbose`  | 启用详细日志输出                   |
| `-P, --parallel` | 并行运行多个实验                   |
| `-n, --dry-run`  | 仅验证配置，不执行评估                |

---

## 评估器模块格式

被 `eval.py` 加载的实验模块需在顶层定义一个评估器对象，默认变量名为 `__evaluator__`。

示例：

```python
# experiments/rf_experiment.py
from sklearn.ensemble import RandomForestClassifier
from common.eval import StandardEvaluator

__evaluator__ = StandardEvaluator(
    dataset="data/dataset.joblib",
    estimator=RandomForestClassifier(n_estimators=100),
    n_rounds=5,
    n_folds=5,
    output_dir="outputs/rf",
)
```

`eval.py` 会自动加载该对象，并根据其配置执行完整的评估流程。

---

## 输出示例

```
┌──────────────────────────────────────┐
│   Classification Evaluation - eval.py│
└──────────────────────────────────────┘

── Loading Evaluators ─────────────────
Loading: experiments/rf_experiment.py
  ✓ Loaded RandomForestClassifier
Loaded 1 evaluator(s)
───────────────────────────────────────

── Validation ─────────────────────────
── Validating: rf_experiment.py ───────
  Algorithm: RandomForestClassifier
  Primary Metric: BAcc
  Experiment Name: RandomForestClassifier
  Rounds: 5
  Folds: 5
  ...
  ✓ Valid
───────────────────────────────────────

── Running Evaluations ────────────────
...

✓ Experiment complete: a1b2c3d4
Results saved to:
outputs/rf/RandomForestClassifier_20260118_143052_a1b2c3d4
Best BAcc: 0.8542
```

---

## 开发指南

### 添加新的脚本

1. 在 `scripts/` 目录下创建新的 Python 文件
2. 添加 shebang 与模块级文档字符串
3. 确保脚本可从任意工作目录运行，示例：

```python
#!/usr/bin/env python3
"""脚本功能说明。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.eval import BaseEvaluator
from common.cli import console
```

4. 使用 `argparse` 解析命令行参数
5. 使用 `console` 模块进行统一格式化输出
6. 在本 README 中补充脚本说明
