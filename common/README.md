# common

`common/` 是 **skeval 的基础设施层**，用于提供与具体算法无关的通用能力，包括评估流程、指标计算、日志记录、可视化以及命令行输出工具。

---

## 目录结构

```
common/
├── __init__.py
├── cli/                 # 命令行与控制台输出工具
│   ├── __init__.py
│   ├── ansi.py          # ANSI 颜色与样式支持
│   └── console.py       # 统一控制台输出接口
├── dataset.py           # 数据集加载与序列化
├── eval.py              # 评估流程框架
├── logger.py            # 结构化日志记录
├── metrics.py           # 分类指标计算
└── visualize.py         # 评估结果可视化
```

---

## 核心模块概览

从使用频率与重要性角度，`common/` 的核心模块依次为：

1. `eval.py` —— 评估流程框架
2. `metrics.py` —— 指标计算
3. `visualize.py` —— 结果可视化
4. `dataset.py` —— 数据集抽象
5. `logger.py` —— 结构化日志
6. `cli/` —— 命令行输出工具

以下按模块逐一说明。

---

## eval.py

评估流程核心模块，定义整个实验的**生命周期与执行结构**。

### 核心类

| 类                   | 说明                      |
|---------------------|-------------------------|
| `BaseEvaluator`     | 抽象基类，定义多轮 k-fold 交叉验证流程 |
| `StandardEvaluator` | 标准实现，适用于 sklearn 兼容的估计器 |
| `EvaluationResult`  | 实验级结果字典类型               |
| `FoldResult`        | 单折评估结果字典类型              |

---

### 执行流程概览

```
run()
 ├─► 实验初始化（目录、日志、配置）
 ├─► load_data() → (X, y)
 ├─► for round in n_rounds:
 │    └─► for fold in n_folds:
 │         ├─► create_model() → model
 │         ├─► train_fold(model, ...)
 │         └─► 记录指标 / 保存模型
 ├─► 聚合各折与各轮结果
 ├─► 生成可视化输出
 └─► 返回 EvaluationResult
```

---

### 子类实现约定

| 成员               | 必需 | 说明                  |
|------------------|----|---------------------|
| `algorithm_name` | ✓  | 算法名称（property）      |
| `load_data()`    | ✓  | 返回 `(X, y)`         |
| `create_model()` | ✓  | 返回新的 `Estimator` 实例 |
| `primary_metric` |    | 主指标，默认 `"BAcc"`     |
| `config_dict`    |    | 额外配置字典（用于记录）        |
| `train_fold()`   |    | 自定义单折训练逻辑           |
| `_on_*` hooks    |    | 生命周期回调              |

---

### 示例

```python
from common.eval import BaseEvaluator


class MyEvaluator(BaseEvaluator):
    def __init__(self, data_path: str, hidden_size: int, **kwargs):
        super().__init__(**kwargs)
        self.data_path = data_path
        self.hidden_size = hidden_size

    @property
    def algorithm_name(self) -> str:
        return "MyModel"

    def load_data(self):
        data = np.load(self.data_path)
        return data["X"], data["y"]

    def create_model(self):
        return MyModel(hidden_size=self.hidden_size)
```

---

## metrics.py

分类指标计算模块，面向**不平衡多分类**研究场景设计。

### 指标覆盖范围

| 类别        | 指标                                 |
|-----------|------------------------------------|
| 基础        | `Acc`, `BAcc`                      |
| Precision | `MaP`, `MiP`, `WP`                 |
| Recall    | `MaR`, `MiR`, `WR`                 |
| F1        | `MaF1`, `MiF1`, `WF1`              |
| F-beta    | `MaF2`, `MaF05`                    |
| 相关性       | `MCC`, `Kappa`                     |
| 概率        | `LogLoss`                          |
| AUC       | `MaAUC`, `MiAUC`, `WAUC`, `OVOAUC` |
| 不平衡       | `GMean`                            |
| Top-k     | `Top2Acc`, `Top3Acc`, `Top5Acc`    |

---

### 核心接口

```python
from common.metrics import Metric

metric = Metric.from_preds(
    y_true=y_test,
    y_scores=y_scores,
    y_pred=y_pred,
)

metrics_dict = metric.as_dict()
print(metrics_dict["BAcc"])
```

### 类型定义

* `MetricDict`：指标结果 TypedDict
* `MetricsSpec`：指标名称 Literal 类型

---

## visualize.py

评估结果可视化模块，目标是**直接生成可用于论文或报告的图表**。

### 全局样式约定

* 字体：Times New Roman
* DPI：300
* 配色：专业科研色板（Steel Blue、Mulberry、Orange 等）

---

### 绘图函数

| 函数                            | 说明           |
|-------------------------------|--------------|
| `plot_fold_metrics()`         | 各折指标柱状图      |
| `plot_round_summary()`        | 各轮指标汇总       |
| `plot_metrics_comparison()`   | 指标对比（含误差棒）   |
| `plot_metrics_radar()`        | 雷达图          |
| `plot_metrics_heatmap()`      | 指标热力图        |
| `plot_roc_curve_binary()`     | 二分类 ROC      |
| `plot_roc_curve_multiclass()` | 多分类 ROC（OvR） |
| `plot_pr_curve_binary()`      | 二分类 PR       |
| `plot_pr_curve_multiclass()`  | 多分类 PR       |
| `plot_confusion_matrix()`     | 混淆矩阵         |
| `plot_per_class_metrics()`    | 各类别 P/R/F1   |
| `plot_class_distribution()`   | 类别分布         |
| `plot_calibration_curve()`    | 校准曲线         |
| `plot_evaluation_summary()`   | 综合评估图（6 子图）  |

---

### 示例

```python
from common import visualize

fig = visualize.plot_confusion_matrix(y_true, y_pred, normalize="true")
visualize.save_figure(fig, "outputs/confusion_matrix.png")

fig = visualize.plot_roc_curve_multiclass(y_true, y_scores)
visualize.save_figure(fig, "outputs/roc_curves.png")
```

---

## dataset.py

数据集加载与序列化模块，提供统一的数据抽象。

### 数据格式

使用 `joblib` 序列化字典，包含：

| 键        | 类型          | 说明      |
|----------|-------------|---------|
| `ids`    | `List[str]` | 样本标识    |
| `data`   | `ndarray`   | 特征矩阵    |
| `target` | `ndarray`   | 标签      |
| `info`   | `Dict`      | 元信息（可选） |

---

### 示例

```python
from common.dataset import Dataset

ds = Dataset.load("data/dataset.joblib")
print(len(ds.ids), ds.data.shape, len(np.unique(ds.target)))

ds.dump("data/new_dataset.joblib")
```

---

## logger.py

结构化日志模块，输出 **JSONL 格式**，用于实验追踪与后处理分析。

### 日志事件类型

* `step`
* `round_summary`
* `experiment_summary`
* `optimization_step`
* `model_saved`
* `error`

---

## cli/

命令行界面与控制台输出工具，用于统一交互体验。

### console.py 提供的能力

* 结构化输出（header / step / separator）
* 语义化信息（success / warning / error）
* 数据展示（表格、列表）
* 交互（confirm / loading）

---

## 扩展指南（索引）

* 新指标：`metrics.py`
* 新可视化：`visualize.py`
* 新日志事件：`logger.py`
* 自定义评估器：`eval.py → BaseEvaluator`
