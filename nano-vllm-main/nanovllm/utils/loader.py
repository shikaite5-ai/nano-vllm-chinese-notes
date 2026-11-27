import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


# 把模型检查点中的权重复制到目标参数中。
def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    # 默认情况是权重形状已经一致，直接把 checkpoint 数值复制进模型参数。
    param.data.copy_(loaded_weight)  # 把加载到的权重直接复制进模型参数


# 遍历模型参数名称并从检查点加载对应权重。
def load_model(model: nn.Module, path: str):
    # safetensors 是模型权重文件格式；逐文件、逐参数地加载避免一次占用过多内存。
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})  # 读取模型是否定义了合并权重映射
    for file in glob(os.path.join(path, "*.safetensors")):  # 遍历模型目录下所有 safetensors 文件
        with safe_open(file, "pt", "cpu") as f:  # 以只读方式在 CPU 上打开当前权重文件
            for weight_name in f.keys():  # 逐个读取文件中的参数名称
                for k in packed_modules_mapping:  # 逐个检查名称是否属于合并参数
                    # 某些 Qwen 权重原本分开保存；按映射装入合并后的 QKV/MLP 参数区域。
                    if k in weight_name:  # 判断当前参数名是否包含映射关键字
                        v, shard_id = packed_modules_mapping[k]  # 取得目标模块名和目标子分片编号
                        param_name = weight_name.replace(k, v)  # 把 checkpoint 名称替换成模型中的参数名
                        param = model.get_parameter(param_name)  # 按名称找到模型里的目标参数对象
                        weight_loader = getattr(param, "weight_loader")  # 取得该参数自带的专用加载函数
                        weight_loader(param, f.get_tensor(weight_name), shard_id)  # 读取权重并写入合并参数的指定子段
                        break  # 已经匹配后停止检查其他映射
                else:
                    # for-else 中的 else 仅在循环没有 break 时运行，即名称未命中打包映射。
                    param = model.get_parameter(weight_name)  # 未命中映射时按原名称取得参数
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)  # 优先使用参数专用加载器否则使用默认复制
                    weight_loader(param, f.get_tensor(weight_name))  # 读取权重并调用选中的加载函数
