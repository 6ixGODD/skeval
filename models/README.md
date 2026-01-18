# models

`models/` 目录用于存放**模型相关的定义与实现**，包括单模型封装、集成方法以及多模型融合策略。

该目录只关注**模型的行为与接口规范**，不涉及实验流程控制、数据加载或评估调度逻辑。

---

## 目录结构

```
models/
├── __init__.py
└── types.py      # 模型接口与协议定义
```

---

## 模块说明

### types.py

`types.py` 用于定义模型需遵循的**类型协议（Protocol）**，用于：

* 约束模型接口形式
* 提供静态类型检查支持
* 在运行时进行接口一致性验证

---

## 协议定义

### 协议列表

| 协议                  | 说明                                     |
| ------------------- | -------------------------------------- |
| `Estimator`         | 估计器接口（`fit / predict / predict_proba`） |
| `LoggingNamespaced` | 日志命名空间协议                               |

---

### Estimator

`Estimator` 定义了一个 **sklearn 兼容的估计器接口协议**。
所有可被评估器调用的模型都必须满足该协议。

```python
@t.runtime_checkable
class Estimator(t.Protocol):
    def fit(self, X, y): ...
    def predict(self, X) -> npt.NDArray[np.uint8]: ...
    def predict_proba(self, X) -> npt.NDArray[np.float32]: ...
```

---

#### 方法语义

| 方法                 | 输入                                               | 输出                            |
| ------------------ | ------------------------------------------------ | ----------------------------- |
| `fit(X, y)`        | 特征矩阵 `(n_samples, n_features)`，标签 `(n_samples,)` | 返回 `self`                     |
| `predict(X)`       | 特征矩阵 `(n_samples, n_features)`                   | 预测标签 `(n_samples,)`           |
| `predict_proba(X)` | 特征矩阵 `(n_samples, n_features)`                   | 概率矩阵 `(n_samples, n_classes)` |

---

#### 运行时接口检查

`Estimator` 使用 `typing.runtime_checkable` 标注，可在运行时进行接口一致性验证：

```python
from models.types import Estimator
from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier()
assert isinstance(clf, Estimator)  # True
```

这使得 `sklearn` 原生模型可以直接用于评估流程，而无需额外包装。

---

### LoggingNamespaced

`LoggingNamespaced` 是一个**可选协议**，用于为模型提供独立的日志命名空间。

```python
@t.runtime_checkable
class LoggingNamespaced(t.Protocol):
    __logging_namespace__: t.ClassVar[str]
```

实现该协议的模型将获得以下能力：

* 自动创建独立日志记录器
* 在评估流程中生成按模型区分的日志文件

---

#### 使用示例

```python
import logging
import typing as t

class MyModel:
    __logging_namespace__: t.ClassVar[str] = "models.mymodel"

    def __init__(self):
        self.logger = logging.getLogger(self.__logging_namespace__)

    def fit(self, X, y):
        self.logger.info("开始训练")
        ...
```

评估器（`BaseEvaluator`）会自动检测该协议，并为模型配置相应的日志输出。

---

## 开发指南

### 添加新模型

1. 在 `models/` 目录下创建新的模块文件
2. 实现 `Estimator` 协议定义的接口
3. （可选）实现 `LoggingNamespaced` 协议以启用独立日志
4. 在本 README 中补充模型说明

---

### 示例：自定义分类器

```python
# models/my_classifier.py
from __future__ import annotations

import logging
import typing as t

import numpy as np
import numpy.typing as npt

class MyClassifier:
    """示例自定义分类器。"""

    __logging_namespace__: t.ClassVar[str] = "models.my_classifier"

    def __init__(self, param: int = 10):
        self.param = param
        self.logger = logging.getLogger(self.__logging_namespace__)
        self.classes_: t.Optional[npt.NDArray[np.int_]] = None

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int_],
    ) -> "MyClassifier":
        self.logger.info(f"训练样本数: {len(y)}")
        self.classes_ = np.unique(y)
        # 训练逻辑
        ...
        return self

    def predict(
        self,
        X: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.uint8]:
        # 预测逻辑
        ...
        return predictions.astype(np.uint8)

    def predict_proba(
        self,
        X: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float32]:
        # 概率预测逻辑
        ...
        return probabilities.astype(np.float32)
```

---

### 模型规范约定

* 必须实现 `Estimator` 协议的全部方法
* `fit()` 必须返回 `self`
* `predict()` 返回 `uint8` 类型数组
* `predict_proba()` 返回 `float32` 类型数组，形状为 `(n_samples, n_classes)`
* 建议支持 `get_params()` / `set_params()`，以兼容 sklearn 工具（如 `clone()`）
* 使用完整的类型注解与文档字符串

---

## 模型融合与扩展建议

多模型集成与融合逻辑也应置于 `models/` 目录中，推荐的组织方式如下：

```
models/
├── types.py
├── base.py            # 基础模型封装
├── ensemble/          # 集成方法
│   ├── __init__.py
│   ├── voting.py
│   └── stacking.py
└── fusion/            # 融合策略
    ├── __init__.py
    └── multimodal.py
```
