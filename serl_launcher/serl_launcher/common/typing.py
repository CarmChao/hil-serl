from typing import Any, Callable, Dict, Sequence, Union
import torch
import numpy as np

Params = Dict[str, torch.Tensor]  # PyTorch用字典存储参数，也可用nn.Module.state_dict()
Shape = Sequence[int]
Dtype = torch.dtype  # 明确使用torch的数据类型
InfoDict = Dict[str, float]

# PyTorch的数组类型（支持CPU/GPU张量）
Array = Union[torch.Tensor, np.ndarray]
Data = Union[Array, Dict[str, "Data"]]
Batch = Dict[str, Data]

# PyTorch的方法表示（支持字符串或可调用对象）
ModuleMethod = Union[str, Callable, None]
