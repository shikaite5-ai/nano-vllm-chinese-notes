import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead

# 该文件作用是实现 Qwen3 模型的前向计算，包括注意力、MLP、解码层和整个模型的组合。Qwen3 模型的官方实现可能不支持某些特性（如张量并行、KV Cache 等），所以需要在 nanovllm 中重新实现这些模块以便更好地集成和优化。

# 执行 Qwen3 的 QKV 投影、位置编码和注意力计算。QKV 投影的意思是把输入隐藏状态映射成 Query、Key、Value 三个张量
class Qwen3Attention(nn.Module):

    # 创建 QKV 投影、旋转位置编码和输出投影。
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
    ) -> None:
        # 张量并行把 注意力头分给不同 GPU ；每张卡只持有总头数的一部分。
        super().__init__()  # 先初始化 PyTorch 模块基类
        tp_size = dist.get_world_size()  # 取得张量并行使用的 GPU 数量
        self.total_num_heads = num_heads  # 记录模型原始的 Query 头总数
        assert self.total_num_heads % tp_size == 0  # 确保 Query 头可以 平均分给 所有 GPU
        self.num_heads = self.total_num_heads // tp_size  # 计算当前 GPU 负责的 Query 头数
        self.total_num_kv_heads = num_kv_heads  # 记录模型原始的 KV 头总数，KV 头就是为每个 token 生成 Key 和 Value 的注意力头
        assert self.total_num_kv_heads % tp_size == 0  # 确保 KV 头可以 平均分给 所有 GPU
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # 计算当前 GPU 负责的 KV 头数
        self.head_dim = head_dim or hidden_size // self.total_num_heads  # 确定每个注意力头的向量维度，如果 head_dim 参数被提供，就使用它；否则就用 hidden_size 除以总的注意力头数来计算每个头的维度。
        self.q_size = self.num_heads * self.head_dim  # 计算当前 GPU 上 Query 的总宽度，即 每个 Query 头的维度 * 当前 GPU 上的 Query 头数
        self.kv_size = self.num_kv_heads * self.head_dim  # 计算当前 GPU 上 Key 或 Value 的总宽度，即 每个 KV 头的维度 * 当前 GPU 上的 KV 头数
        self.scaling = self.head_dim ** -0.5  # 保存注意力分数的缩放系数
        self.qkv_bias = qkv_bias  # 记录 QKV 投影是否带偏置，偏置的作用是在计算 Q、K、V 时增加一个可学习的偏移量，帮助模型更好地拟合数据。

        self.qkv_proj = QKVParallelLinear(  # 创建一次同时计算 Q、K、V 的并行线性层，QKVParallelLinear来自库
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(  # 创建把多头注意力结果投影回隐藏维度的层，原理是把每个注意力头的输出向量拼接起来，然后通过一个线性变换映射回原始的隐藏维度。
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):  # 配置提供缩放字典时读取其中的 RoPE 基数
            rope_theta = rope_scaling.get("rope_theta", rope_theta)  # 没有单独基数时继续使用传入默认值
        self.rotary_emb = get_rope(  # 创建旋转位置编码模块
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(  # 创建真正执行 FlashAttention 的模块
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:  # 无 QKV 偏置时按 Qwen3 结构增加 Q/K 归一化
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)  # 创建每个 Query 头使用的 RMSNorm
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)  # 创建每个 Key 头使用的 RMSNorm

    # 生成 Q、K、V，运行注意力并投影回隐藏维度。
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # QKV 合并做一次线性变换，再拆成 Query、Key、Value 三个张量。
        qkv = self.qkv_proj(hidden_states)  # 把隐藏状态一次 投影成 合并 的 QKV
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # 按预先计算的宽度拆出 Q、K、V
        q = q.view(-1, self.num_heads, self.head_dim)  # 把 Query 整理成 token、头、头维度三维形状。“整理成多头形状”即把 Query，Key，Value 张量从多头串接形式 [1,2,3,4,5,6] 变成多头分开形式 [1,2],[3,4],[5,6]，方便后续计算注意力分数。
        k = k.view(-1, self.num_kv_heads, self.head_dim)  # 把 Key 整理成 token、KV 头、头维度三维形状
        v = v.view(-1, self.num_kv_heads, self.head_dim)  # 把 Value 整理成 token、KV 头、头维度三维形状
        if not self.qkv_bias:  # 无偏置版本需要额外 归一化 Q 和 K（RMSNorm）
            q = self.q_norm(q)  # 分别归一化每个 Query 头
            k = self.k_norm(k)  # 分别归一化每个 Key 头
        q, k = self.rotary_emb(positions, q, k)  # 根据 token 位置旋转 Query 和 Key
        o = self.attn(q, k, v)  # 计算注意力并得到各头输出，包括将 KV 写入 KV Cache，然后进行 Grouped-Query Causal Attention 计算
        output = self.o_proj(o.flatten(1, -1))  # 先拼平多头结果再做输出投影（把注意力头拼接后的结果 映射回模型隐藏维度，和后面的层对接），flatten 输入的参数意思是从第 1 维开始，到最后一维结束
        return output  # 返回本层注意力结果


# 执行 Qwen3 解码层中的前馈网络计算。
class Qwen3MLP(nn.Module):

    # 创建门控上投影和下投影组成的前馈网络。
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.gate_up_proj = MergedColumnParallelLinear(  # 创建合并保存 gate 和 up 的列并行投影
            hidden_size,
            [intermediate_size] * 2,  # 两个逻辑输出的宽度都为 I，所以合并后的完整宽度为 2I
            bias=False,
        )
        self.down_proj = RowParallelLinear(  # 创建把中间维度投回隐藏维度的行并行层
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"  # 确认模型要求使用 SiLU 激活
        self.act_fn = SiluAndMul()  # 创建执行 SwiGLU 门控的激活模块

    # 执行门控激活和两次线性投影。
    def forward(self, x):
        # gate/up 两路投影合并计算，SwiGLU 激活后再投影回 hidden_size。
        gate_up = self.gate_up_proj(x)  # 一次得到 gate 和 up 两路投影结果 G,U
        # G 和 U 分别是同一个输入经过两组不同权重，计算出来的两份中间特征
        # G 是 门控分支，经过 SiLU 后，为 U 的各个位置提供调节值。它参与决定哪些特征被增强、减弱或改变方向
        # U 是特征分支，提供另一份待调节的中间特征
        x = self.act_fn(
            gate_up)  # 执行 SiLU 门控和逐元素乘法。这个乘法获得 M = SiLU(G) ⊙ U，即 MLP 的中间特征向量
        x = self.down_proj(x)  # 把中间结果投影回隐藏维度
        return x  # 返回 MLP 输出


# 组合归一化、注意力和 MLP 形成一个 Transformer 解码层。
class Qwen3DecoderLayer(nn.Module):

    # 创建本层注意力、MLP 和两处 RMSNorm。
    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.self_attn = Qwen3Attention(  # 根据模型配置创建自注意力子层
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(  # 根据模型配置创建 MLP 子层
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 创建进入注意力前的 RMSNorm
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 创建进入 MLP 前的 RMSNorm

    # 依次执行归一化注意力和归一化前馈计算并加残差。
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Transformer 层由注意力和 MLP 两部分组成；residual 在层间传递残差和。
        if residual is None:  # 第一层还没有从上一层传来的残差
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states  # 归一化输入并把原输入作为初始残差
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)  # 把上一层残差相加后再归一化
        hidden_states = self.self_attn(positions, hidden_states)  # 用归一化结果执行自注意力
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)  # 把注意力输出加入残差并再次归一化
        hidden_states = self.mlp(hidden_states)  # 用归一化结果执行 MLP
        return hidden_states, residual  # 把 MLP 输出和累计残差交给下一层


# 依次运行词嵌入和多个 Qwen3 解码层。
class Qwen3Model(nn.Module):

    # 创建 token 嵌入层和多个解码层。
    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)  # 创建按词表切分的 token 嵌入层
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])  # 用列表推导式创建全部 Decoder 层
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 创建模型末尾的 RMSNorm

    # 把 token 转成隐藏状态并逐层执行 Transformer。
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # token ID 先变成向量，再依次通过 ModuleList 中的每个 Decoder 层。
        hidden_states = self.embed_tokens(input_ids)  # 把整数 token ID 查表变成隐藏向量
        residual = None  # 进入第一层前还没有累计残差
        for layer in self.layers:  # 按顺序遍历全部 Decoder 层
            hidden_states, residual = layer(positions, hidden_states, residual)  # 用本层输出更新隐藏状态和残差
        hidden_states, _ = self.norm(hidden_states, residual)  # 把最后一层 MLP 输出加回残差并归一化
        return hidden_states  # 返回模型最终隐藏状态


# 封装 Qwen3 主体网络及生成下一个 token 所需的输出头。
class Qwen3ForCausalLM(nn.Module):
    # 权重名映射：把模型文件中分开的投影权重装入本实现合并后的参数张量。
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),  # 把 q_proj 权重装入合并 QKV 的 Q 区域
        "k_proj": ("qkv_proj", "k"),  # 把 k_proj 权重装入合并 QKV 的 K 区域
        "v_proj": ("qkv_proj", "v"),  # 把 v_proj 权重装入合并 QKV 的 V 区域
        "gate_proj": ("gate_up_proj", 0),  # 把 gate_proj 权重装入合并 MLP 的第一段
        "up_proj": ("gate_up_proj", 1),  # 把 up_proj 权重装入合并 MLP 的第二段
    }

    # 创建 Qwen3 主体网络和词表输出头。
    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()  # 先初始化 PyTorch 模块基类
        self.model = Qwen3Model(config)  # 创建不含词表输出头的 Qwen3 主体
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)  # 创建把隐藏状态映射到词表分数的输出头
        if config.tie_word_embeddings:  # 配置要求时让输入嵌入和输出头共享权重
            self.lm_head.weight.data = self.model.embed_tokens.weight.data  # 让两个模块引用同一份权重数据

    # 运行主体网络并生成最后一层隐藏状态。
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)  # 调用 Qwen3 主体计算隐藏状态

    # 把隐藏状态转换为每个词表 token 的预测分数。
    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # LM Head 把隐藏向量映射为词表中每个 token 的分数（logits）。
        return self.lm_head(hidden_states)  # 把隐藏状态投影成完整词表 logits
