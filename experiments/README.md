# experiments

本目录用于存放**实验配置模块**（experiment configuration modules）。

实验文件本质上是一个普通的 Python 模块：在模块顶层定义一个评估器对象（通常命名为 `__evaluator__`）。评估入口脚本（如
`scripts/eval.py`）会导入该模块，读取评估器实例，完成配置校验并执行完整评估流程。

---

## 命名建议

推荐用“模型/方法 + 关键信息”的方式命名，避免 `test.py` 这类不具可读性的名字。例如：

- `rf_baseline.py`：RandomForest 基线
- `svm_rbf.py`：SVM（RBF kernel）
- `xgb_tuned_v2.py`：调参版本（显式版本号）
- `ablation_no_scaling.py`：消融实验（明确改变点）

---

## 实验模块的最小格式

每个实验模块需要定义一个评估器实例：

```python
from common.eval import StandardEvaluator
from sklearn.ensemble import RandomForestClassifier

__evaluator__ = StandardEvaluator(
    dataset="data/dataset.joblib",
    estimator=RandomForestClassifier(),
)
````

默认变量名为 `__evaluator__`。如需改名，可在命令行中使用 `--varname NAME` 指定。

---

## 运行实验

### 运行单个实验

```bash
uv run python scripts/eval.py experiments/rf_baseline.py
```

### 运行多个实验

```bash
uv run python scripts/eval.py experiments/*.py
```

### 并行运行

```bash
uv run python scripts/eval.py experiments/*.py --parallel
```

并行模式使用多进程。请确保：

* estimator 与 evaluator 可被序列化（picklable）
* 尽量避免在实验文件中定义 lambda、局部类等不可序列化对象

### 仅验证配置（不执行）

```bash
uv run python scripts/eval.py experiments/rf_baseline.py --dry-run
```

### 输出更详细日志

```bash
uv run python scripts/eval.py experiments/rf_baseline.py --verbose
```

---

## 输出目录结构

每次运行会在 `output_dir` 下创建一个独立的实验目录：

```
<output_dir>/
  <experiment_name>_<timestamp>_<exp_id>/
    config.json
    system_info.json
    log.jsonl
    results.csv
    summary.json
    models/            # 可选：每折模型
    predictions/       # 可选：每折预测（y_true / y_pred / y_scores）
    visualizations/    # 可选：可视化图表
    logs/              # 可选：模型独立日志（LoggingNamespaced）
```

文件说明：

* `config.json`：本次实验的配置快照（用于复现）
* `system_info.json`：运行环境信息（平台、Python、CPU、内存等）
* `log.jsonl`：结构化日志（JSON Lines），便于后处理分析
* `results.csv`：逐折（round/fold）指标明细
* `summary.json`：聚合结果（mean/std）

---

## 实践建议（科研向）

* **可复现性**：同时固定 CV 的 `random_state` 与 estimator 的 `random_state`
* **可比性**：不同实验尽量保持相同的 `n_rounds / n_folds`，否则结果不可直接对比
* **不平衡数据**：优先使用 `primary_metric="BAcc"` 或 Macro-F1 类指标作为主指标
* **分层清晰**：

    * `common/`：评估、指标、日志、可视化等通用能力
    * `models/`：模型/集成/融合等算法实现
    * `experiments/`：仅负责“把这些东西拼起来跑”

---

## 示例

* `experiments/rf_baseline.py`：RandomForest 基线示例（配置型实验文件）
