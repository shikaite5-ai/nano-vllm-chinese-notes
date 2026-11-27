# `qwen3.py` 完整计算过程与公式

> 对应源码：`nanovllm/models/qwen3.py`
>
> 本文严格按照源码中的类和方法顺序整理。为了把 `qwen3.py` 中调用的操作解释完整，文中也展开了 `RMSNorm`、`SiluAndMul`、RoPE、FlashAttention、KV Cache、张量并行嵌入和线性层的实际计算。

---

## 0. 总体计算路线

一次 Qwen3 前向计算可以概括为：

$$
\text{token ID}
\rightarrow \text{Embedding}
\rightarrow \text{Decoder Layer}_1
\rightarrow \cdots
\rightarrow \text{Decoder Layer}_L
\rightarrow \text{Final RMSNorm}
\rightarrow \text{LM Head}
\rightarrow \text{logits}
$$

每个 Decoder Layer 内部为：

$$
\text{输入}
\rightarrow \text{RMSNorm}
\rightarrow \text{Causal Self-Attention}
\rightarrow \text{残差相加}
\rightarrow \text{RMSNorm}
\rightarrow \text{SwiGLU MLP}
\rightarrow \text{残差相加}
$$

需要特别注意：源码为了减少单独的“残差相加”操作，使用 `RMSNorm(x, residual)` 融合执行残差相加与归一化。因此，Python 变量 `hidden_states` 不一定始终表示完整的残差流，后文会按源码真实行为展开。

---

## 1. 符号和张量形状

| 符号 | 含义 |
|---|---|
| $T$ | 当前批次实际送入模型计算的 token 总数。多条序列会在 token 维度拼接 |
| $B$ | 当前批次中的序列数量 |
| $H$ | `hidden_size`，模型隐藏维度 |
| $I$ | `intermediate_size`，MLP 中间维度 |
| $V$ | `vocab_size`，词表大小 |
| $L$ | `num_hidden_layers`，Decoder Layer 数量 |
| $N_q$ | `num_attention_heads`，Query 头总数 |
| $N_{kv}$ | `num_key_value_heads`，Key/Value 头总数 |
| $d$ | `head_dim`，每个注意力头的维度 |
| $P$ | 张量并行进程数，即 `dist.get_world_size()` |
| $r$ | 当前张量并行进程编号，即 `dist.get_rank()` |
| $n_q=N_q/P$ | 当前进程负责的 Query 头数 |
| $n_{kv}=N_{kv}/P$ | 当前进程负责的 KV 头数 |
| $X$ | 隐藏状态，通常形状为 $[T,H]$ |
| $W$ | 可学习权重，来自已有的 Qwen3 模型。PyTorch `F.linear(x, W, b)` 实际计算 $xW^\mathsf{T}+b$ |

源码要求：

$$
N_q \bmod P=0,\qquad N_{kv}\bmod P=0
$$

如果配置显式提供 `head_dim`，则直接使用它；否则：

$$
d=\frac{H}{N_q}
$$

当前进程上的 Q、K、V 宽度分别是：

$$
q\_size=n_qd,\qquad kv\_size=n_{kv}d
$$

注意力分数的缩放系数是：

$$
s=d^{-1/2}=\frac{1}{\sqrt d}
$$

---

Qwen3 的参数包括以下部分：
| 部分 | 参数举例 | 用途 |
|---|---|---|
| 输入词嵌入 | `embed_tokens.weight` | 把 token ID 查表转换成向量 |
| 注意力层 | $W_Q,W_K,W_V,W_O$ | 生成 Query、Key、Value，并把注意力结果映射回隐藏维度 |
| 注意力归一化 | `q_norm.weight`、`k_norm.weight` | 按头归一化 Q、K；**此实现仅在 `qkv_bias=False` 时创建** |
| MLP 前馈层 | $W_{gate},W_{up},W_{down}$ | 执行 SwiGLU 前馈计算 |
| Decoder 层归一化 | `input_layernorm.weight`、`post_attention_layernorm.weight` | 分别在注意力和 MLP 前归一化 |
| 最终归一化 | `model.norm.weight` | 所有 Decoder 层完成后再归一化 |
| 词表输出头 | `lm_head.weight` | 把最终隐藏向量映射成每个词的预测分数 logits |

# 2. `class Qwen3Attention`

该类完成一层自注意力中的 Q/K/V 投影、Q/K 归一化、RoPE、因果注意力、KV Cache 读写和输出投影。

## 2.1 `Qwen3Attention.__init__`

### 2.1.1 张量并行切分注意力头

完整模型共有 $N_q$ 个 Query 头、$N_{kv}$ 个 KV 头。使用 $P$ 个进程进行张量并行时，每个进程只计算：

$$
n_q=\frac{N_q}{P},\qquad n_{kv}=\frac{N_{kv}}{P}
$$

因此，每个进程本地 Q/K/V 投影的输出宽度为：

$$
D_Q=n_qd,\qquad D_K=D_V=n_{kv}d
$$

### 2.1.2 合并 QKV 投影

`QKVParallelLinear` 把三个逻辑线性层合并成一个参数，但数学意义仍然是三次投影：

$$
Q_{flat}=XW_Q^\mathsf{T}+b_Q
$$

$$
K_{flat}=XW_K^\mathsf{T}+b_K
$$

$$
V_{flat}=XW_V^\mathsf{T}+b_V
$$

源码将它们在最后一维拼接：

$$
QKV=\operatorname{Concat}(Q_{flat},K_{flat},V_{flat})
$$

当前进程的合并输出形状为：

$$
[T,(n_q+2n_{kv})d]
$$

如果 `qkv_bias=False`，上式中的偏置 $b_Q,b_K,b_V$ 均不存在，并且后面会额外对 Q 和 K 做 RMSNorm；如果 `qkv_bias=True`，投影带偏置，但源码不会创建 Q/K RMSNorm。

### 2.1.3 RoPE 基数

默认使用传入的 `rope_theta`。如果 `rope_scaling` 是字典，则源码读取：

$$
\theta_{base}=\text{rope\_scaling.get("rope\_theta", rope\_theta)}
$$

也就是说，字典中存在 `rope_theta` 时优先采用该值，否则继续使用原值。

---

## 2.2 `Qwen3Attention.forward(positions, hidden_states)`

设输入隐藏状态为：

$$
X\in\mathbb{R}^{T\times H}
$$

### 第 1 步：QKV 线性投影

源码：`qkv = self.qkv_proj(hidden_states)`。

$$
QKV=XW_{QKV}^{\mathsf T}+b_{QKV}
$$

其中：

$$
W_{QKV}=\operatorname{Concat}(W_Q,W_K,W_V)
$$

然后按 $[n_qd,n_{kv}d,n_{kv}d]$ 拆开：

$$
(Q_{flat},K_{flat},V_{flat})=\operatorname{Split}(QKV)
$$

### 第 2 步：整理成多头形状

$$
Q=\operatorname{reshape}(Q_{flat},[T,n_q,d])
$$

$$
K=\operatorname{reshape}(K_{flat},[T,n_{kv},d])
$$

$$
V=\operatorname{reshape}(V_{flat},[T,n_{kv},d])
$$

这里第一维是当前轮参加计算的 token，第二维是注意力头，第三维是每个头内部的向量。

### 第 3 步：可选的 Q/K RMSNorm

仅当 `qkv_bias=False` 时执行。对每个 token 的每个头独立归一化。

对一个头向量 $x=(x_1,\ldots,x_d)$：

$$
\operatorname{RMS}(x)=\sqrt{\frac{1}{d}\sum_{j=1}^{d}x_j^2+\varepsilon}
$$

$$
\operatorname{RMSNorm}(x)=\gamma\odot\frac{x}{\operatorname{RMS}(x)}
$$

所以：

$$
Q\leftarrow\operatorname{RMSNorm}_Q(Q),\qquad
K\leftarrow\operatorname{RMSNorm}_K(K)
$$

其中 $\gamma_Q,\gamma_K\in\mathbb{R}^{d}$ 是两个独立的可学习缩放向量。

### 第 4 步：对 Q 和 K 应用 RoPE

对维度序号 $i=0,1,\ldots,d/2-1$，源码预先计算逆频率：

$$
\omega_i=\frac{1}{\theta_{base}^{2i/d}}
$$

对于位置 $p$：

$$
\phi_{p,i}=p\omega_i
$$

$$
c_{p,i}=\cos(\phi_{p,i}),\qquad s_{p,i}=\sin(\phi_{p,i})
$$

本项目的实现把头向量沿最后一维平均分成前后两半：

$$
x=[x^{(1)},x^{(2)}],\qquad x^{(1)},x^{(2)}\in\mathbb{R}^{d/2}
$$

旋转后为：

$$
y^{(1)}=x^{(1)}\odot c_p-x^{(2)}\odot s_p
$$

$$
y^{(2)}=x^{(2)}\odot c_p+x^{(1)}\odot s_p
$$

$$
\operatorname{RoPE}(x,p)=[y^{(1)},y^{(2)}]
$$

因此：

$$
\widetilde Q_t=\operatorname{RoPE}(Q_t,positions_t)
$$

$$
\widetilde K_t=\operatorname{RoPE}(K_t,positions_t)
$$

Value 不使用 RoPE：

$$
\widetilde V=V
$$

### 第 5 步：把本轮 K/V 写入 KV Cache

对于当前计算的第 $t$ 个 token，`slot_mapping[t]` 指定它应写入缓存的物理槽位。记：

$$
s_t=\text{slot\_mapping}[t]
$$

当 $s_t\ne-1$ 时：

$$
K_{cache}[s_t,:,:]\leftarrow\widetilde K_t
$$

$$
V_{cache}[s_t,:,:]\leftarrow V_t
$$

当 $s_t=-1$ 时跳过写入。KV Cache 不改变注意力公式，只是把以前 token 的 K/V 保存在显存中，避免 Decode 时重复计算历史 token。

### 第 6 步：Grouped-Query Causal Attention

如果 $N_q>N_{kv}$，多个 Query 头会共享一个 KV 头。每个 KV 头对应的 Query 头数量为：

$$
g=\frac{N_q}{N_{kv}}
$$

对于 Query 头 $h$，它使用的 KV 头可以表示为：

$$
kv(h)=\left\lfloor\frac{h}{g}\right\rfloor
$$

对序列中位置 $i$ 的 Query 和位置 $j$ 的 Key，未归一化注意力分数为：

$$
e_{i,j}^{(h)}=rac{
\widetilde q_i^{(h)}\cdot
\widetilde k_j^{(kv(h))}
}{\sqrt d}
$$

因为 `causal=True`，当前位置不能看未来 token：

$$
m_{i,j}=
\begin{cases}
0,&j\le i\\
-\infty,&j>i
\end{cases}
$$

加入因果掩码后：

$$
\widehat e_{i,j}^{(h)}=e_{i,j}^{(h)}+m_{i,j}
$$

Softmax 权重为：

$$
a_{i,j}^{(h)}=
\frac{\exp(\widehat e_{i,j}^{(h)})}
{\sum_{u}\exp(\widehat e_{i,u}^{(h)})}
$$

一个 Query 头的输出为：

$$
o_i^{(h)}=\sum_j a_{i,j}^{(h)}v_j^{(kv(h))}
$$

所有 Query 头的结果组成：

$$
O\in\mathbb{R}^{T\times n_q\times d}
$$

#### Prefill 路径

Prefill 一次处理每条请求中尚未命中前缀缓存的多个 token。`cu_seqlens_q` 和 `cu_seqlens_k` 给出各条序列 Q、K/V 在扁平张量中的边界。

对于第 $b$ 条序列：

$$
L_q^{(b)}=cu\_seqlens\_q[b+1]-cu\_seqlens\_q[b]
$$

$$
L_k^{(b)}=cu\_seqlens\_k[b+1]-cu\_seqlens\_k[b]
$$

没有复用前缀时，一般 $L_q^{(b)}=L_k^{(b)}$；复用前缀缓存时，一般：

$$
L_k^{(b)}=L_{prefix}^{(b)}+L_q^{(b)}>L_q^{(b)}
$$

存在 `block_tables` 时，FlashAttention 根据块表从分页 KV Cache 中取得这条序列的历史前缀 K/V，再与本轮的新 K/V 一起参与上面的注意力计算。

#### Decode 路径

Decode 时每条序列通常只提交一个新 Query：

$$
L_q^{(b)}=1
$$

但是它会通过 `block_tables` 和 `context_lens` 读取该序列全部已有 K/V。若当前上下文长度为 $L_{ctx}^{(b)}$，新 Query 实际关注的是缓存中的历史 token 加当前 token：

$$
K^{(b)},V^{(b)}=\text{KVCache 中该序列长度范围内的数据}
$$

这样每轮只需要计算新 token 的 Q/K/V，不需要重新计算此前 token 的 K/V。

### 第 7 步：拼接本地 Query 头

源码 `o.flatten(1, -1)` 把头维度和每头维度合并：

$$
O_{flat}=\operatorname{Concat}(o^{(1)},o^{(2)},\ldots,o^{(n_q)})
$$

$$
O_{flat}\in\mathbb{R}^{T\times n_qd}
$$

### 第 8 步：输出投影与跨进程求和

`o_proj` 是 `RowParallelLinear`。完整输入宽度 $N_qd$ 被分给 $P$ 个进程。第 $r$ 个进程计算：

$$
Y_r=O_{flat,r}W_{O,r}^{\mathsf T}
$$

然后使用 `all_reduce` 求和：

$$
Y=\sum_{r=0}^{P-1}Y_r
$$

所以注意力模块最终输出：

$$
\operatorname{AttentionOut}(X)=YW_O^{\mathsf T}
$$

更准确地写成完整流程：

$$
\operatorname{Qwen3Attention}(X)
=
W_O\,
\operatorname{CausalGQA}
\left(
\operatorname{RoPE}(\operatorname{Norm}(XW_Q)),
\operatorname{RoPE}(\operatorname{Norm}(XW_K)),
XW_V
\right)
$$

上式为了阅读方便省略了转置、偏置和张量并行分片；是否执行 Q/K 的 `Norm` 由 `qkv_bias` 决定。

---

# 3. `class Qwen3MLP`

该类实现 Qwen3 Decoder Layer 中的 SwiGLU 前馈网络。

## 3.1 `Qwen3MLP.__init__`

`gate_up_proj` 将 gate 投影和 up 投影合并计算。两个逻辑输出的宽度都为 $I$，所以合并后的完整宽度为 $2I$。

源码要求：

$$
hidden\_act=\text{"silu"}
$$

`gate_up_proj` 是列并行层，每个进程只保存和计算中间维度的一部分；`down_proj` 是行并行层，最后会跨进程求和。

## 3.2 `Qwen3MLP.forward(x)`

设输入为：

$$
X\in\mathbb{R}^{T\times H}
$$

### 第 1 步：gate 和 up 投影

$$
G=XW_{gate}^{\mathsf T}
$$

$$
U=XW_{up}^{\mathsf T}
$$

源码一次线性计算得到拼接结果：

$$
GU=\operatorname{Concat}(G,U)
$$

$$
GU\in\mathbb{R}^{T\times 2I}
$$

在张量并行时，每个进程只得到 $I/P$ 宽的 $G_r$ 和 $U_r$。

### 第 2 步：SiLU 激活

SiLU 定义为：

$$
\operatorname{SiLU}(z)=z\cdot\sigma(z)
$$

其中 Sigmoid 为：

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

### 第 3 步：SwiGLU 门控乘法

`SiluAndMul` 把合并结果平均分成 $G$ 和 $U$，再逐元素相乘：

$$
M=\operatorname{SiLU}(G)\odot U
$$

$$
M\in\mathbb{R}^{T\times I}
$$

### 第 4 步：down 投影

$$
Y=MW_{down}^{\mathsf T}
$$

$$
Y\in\mathbb{R}^{T\times H}
$$

张量并行下，第 $r$ 个进程计算：

$$
Y_r=M_rW_{down,r}^{\mathsf T}
$$

再跨进程求和：

$$
Y=\sum_{r=0}^{P-1}Y_r
$$

因此，MLP 的整体公式为：

$$
\boxed{
\operatorname{MLP}(X)
=
\left[
\operatorname{SiLU}(XW_{gate}^{\mathsf T})
\odot
(XW_{up}^{\mathsf T})
\right]
W_{down}^{\mathsf T}
}
$$

---

# 4. `class Qwen3DecoderLayer`

该类把两次 RMSNorm、自注意力、SwiGLU MLP 和残差连接组合为一个 Transformer Decoder Layer。

## 4.1 `Qwen3DecoderLayer.__init__`

该方法创建：

1. `self_attn`：一套 Qwen3 自注意力；
2. `mlp`：一套 SwiGLU 前馈网络；
3. `input_layernorm`：进入注意力前的 RMSNorm；
4. `post_attention_layernorm`：进入 MLP 前的 RMSNorm。

设 RMSNorm 输入 $x\in\mathbb{R}^{H}$，计算为：

$$
\operatorname{RMSNorm}_{\gamma}(x)
=
\gamma\odot
\frac{x}{
\sqrt{\frac{1}{H}\sum_{j=1}^{H}x_j^2+\varepsilon}
}
$$

它与 LayerNorm 的区别之一是：RMSNorm 不减去均值。

## 4.2 `Qwen3DecoderLayer.forward(positions, hidden_states, residual)`

### 4.2.1 先理解源码的两个变量

源码把完整残差流拆成两个 Python 变量，以便在下一次 RMSNorm 时融合相加：

- `hidden_states`：刚刚由注意力或 MLP 计算出的“新分支输出”；
- `residual`：此前已经累计的残差主干。

`RMSNorm(x, residual)` 实际执行：

$$
z=x+residual
$$

$$
y=\operatorname{RMSNorm}(z)
$$

并返回：

$$
(y,z)
$$

也就是返回“归一化结果”和“相加后的新残差”。

### 4.2.2 用标准数学变量表示一层计算

令 $X_l$ 表示第 $l$ 个 Decoder Layer 的完整输入残差流。

#### 第 1 步：注意力前归一化

$$
N_l^{attn}=\operatorname{RMSNorm}_{in}(X_l)
$$

#### 第 2 步：自注意力

$$
A_l=\operatorname{Qwen3Attention}(N_l^{attn},positions)
$$

#### 第 3 步：注意力残差连接

$$
Y_l=X_l+A_l
$$

#### 第 4 步：MLP 前归一化

$$
N_l^{mlp}=\operatorname{RMSNorm}_{post}(Y_l)
$$

#### 第 5 步：MLP

$$
M_l=\operatorname{MLP}(N_l^{mlp})
$$

#### 第 6 步：MLP 残差连接

标准意义上的本层完整输出为：

$$
X_{l+1}=Y_l+M_l
$$

但是本方法没有立即单独计算这个加法，而是返回：

$$
(hidden\_states,residual)=(M_l,Y_l)
$$

下一层开头的：

```python
self.input_layernorm(hidden_states, residual)
```

才融合计算：

$$
M_l+Y_l=X_{l+1}
$$

再对它做下一层的输入 RMSNorm。

### 4.2.3 第一层的特殊分支

第一层进入时 `residual is None`，源码执行：

$$
N_0^{attn}=\operatorname{RMSNorm}(X_0)
$$

同时保存：

$$
residual=X_0
$$

它只是初始化上述融合残差表示，并没有丢失残差。

### 4.2.4 一层的总公式

$$
\boxed{
X_{l+1}
=
X_l
+
\operatorname{Attention}(\operatorname{RMSNorm}_{in}(X_l))
+
\operatorname{MLP}
\left(
\operatorname{RMSNorm}_{post}
\left[
X_l+
\operatorname{Attention}(\operatorname{RMSNorm}_{in}(X_l))
\right]
\right)
}
$$

---

# 5. `class Qwen3Model`

该类完成 token 嵌入、全部 Decoder Layer 和最终 RMSNorm。

## 5.1 `Qwen3Model.__init__`

创建的模块为：

$$
\text{Embedding}+L\times\text{DecoderLayer}+\text{Final RMSNorm}
$$

其中 $L=\text{config.num\_hidden\_layers}$。

## 5.2 `Qwen3Model.forward(input_ids, positions)`

设扁平化后的 token ID 为：

$$
input\_ids=(t_1,t_2,\ldots,t_T)
$$

### 第 1 步：词嵌入

完整嵌入矩阵为：

$$
E\in\mathbb{R}^{V\times H}
$$

每个 token 通过查表得到向量：

$$
X_0[i]=E[t_i]
$$

$$
X_0\in\mathbb{R}^{T\times H}
$$

#### 词表张量并行的实际计算

词表被平均切到 $P$ 个进程。第 $r$ 个进程负责：

$$
S_r=r\frac{V}{P},\qquad E_r=(r+1)\frac{V}{P}
$$

局部掩码：

$$
mask_r(t)=
\begin{cases}
1,&S_r\le t<E_r\\
0,&\text{其他}
\end{cases}
$$

局部嵌入结果：

$$
y_r(t)=
\begin{cases}
E_r[t-S_r],&S_r\le t<E_r\\
0,&\text{其他}
\end{cases}
$$

所有进程 `all_reduce` 求和：

$$
X_0(t)=\sum_{r=0}^{P-1}y_r(t)
$$

因为一个 token ID 只属于一个词表分片，所以求和后正好得到真实嵌入。

### 第 2 步：依次通过全部 Decoder Layer

$$
X_{l+1}=\operatorname{DecoderLayer}_l(X_l,positions),
\qquad l=0,1,\ldots,L-1
$$

循环执行后：

$$
X_L=\operatorname{DecoderLayer}_{L-1}(
\cdots\operatorname{DecoderLayer}_0(X_0))
$$

### 第 3 步：最终残差相加与 RMSNorm

最后一层返回的实际 Python 变量仍是：

$$
hidden\_states=M_{L-1},\qquad residual=Y_{L-1}
$$

源码：

```python
hidden_states, _ = self.norm(hidden_states, residual)
```

先恢复最后一层的完整输出：

$$
X_L=M_{L-1}+Y_{L-1}
$$

然后做最终归一化：

$$
H_{final}=\operatorname{RMSNorm}_{final}(X_L)
$$

`Qwen3Model.forward` 返回：

$$
H_{final}\in\mathbb{R}^{T\times H}
$$

---

# 6. `class Qwen3ForCausalLM`

该类把 `Qwen3Model` 和语言模型输出头组合起来。

## 6.1 `packed_modules_mapping`

检查点中 Q、K、V 和 gate、up 的权重是分开命名的，而 nano-vLLM 为提高计算效率，把它们保存到合并参数中。

QKV 合并可以表示为：

$$
W_{qkv}=
\begin{bmatrix}
W_q\\
W_k\\
W_v
\end{bmatrix}
$$

MLP 的 gate/up 合并可以表示为：

$$
W_{gate\_up}=
\begin{bmatrix}
W_{gate}\\
W_{up}
\end{bmatrix}
$$

这里是参数存放方式的合并，不会改变模型的数学结果。

## 6.2 `Qwen3ForCausalLM.__init__`

创建：

1. `self.model`：输出最终隐藏状态；
2. `self.lm_head`：把隐藏维度 $H$ 映射到词表维度 $V$。

如果 `tie_word_embeddings=True`，输入嵌入矩阵与输出头共享参数：

$$
W_{LM}=E
$$

如果不共享，则 $W_{LM}$ 是独立学习的参数。

## 6.3 `Qwen3ForCausalLM.forward(input_ids, positions)`

该方法只是调用主体模型：

$$
H_{final}=\operatorname{Qwen3Model}(input\_ids,positions)
$$

它返回隐藏状态，尚未在这里计算词表 logits。

## 6.4 `Qwen3ForCausalLM.compute_logits(hidden_states)`

### 第 1 步：Prefill 时选择每条序列的最后一个 Query

多条序列在 token 维度拼接后，第 $b$ 条序列的结束边界为：

$$
end_b=cu\_seqlens\_q[b+1]
$$

它在扁平隐藏状态中的最后一个下标为：

$$
last_b=end_b-1
$$

Prefill 时只保留：

$$
H_{sample}[b]=H_{final}[last_b]
$$

原因是生成下一个 token 时，每条提示词只需要最后位置的预测结果，不需要对提示词中的每个历史位置都计算和收集完整词表 logits。

Decode 时每条活跃序列本来通常就只有一个当前 token，因此直接使用传入的隐藏状态。

### 第 2 步：LM Head 投影

对待采样的隐藏向量 $h$：

$$
logits=hW_{LM}^{\mathsf T}
$$

对某个词表 token $v$：

$$
logit_v=h\cdot W_{LM}[v]
$$

本实现的 LM Head 没有偏置。

### 第 3 步：收集词表并行结果

第 $r$ 个进程只保存词表的一段权重，因此先计算局部 logits：

$$
logits_r=hW_{LM,r}^{\mathsf T}
$$

其形状为：

$$
[B,V/P]
$$

然后把所有进程的结果收集到 rank 0，并沿词表维度拼接：

$$
logits=
\operatorname{Concat}
(logits_0,logits_1,\ldots,logits_{P-1})
$$

$$
logits\in\mathbb{R}^{B\times V}
$$

只有 rank 0 得到完整 logits；其他工作进程返回 `None`。后续采样也由 rank 0 使用这些完整 logits 完成。

> `compute_logits` 只计算未归一化分数 logits。Softmax、temperature、top-k、top-p 和随机采样不在 `qwen3.py` 中完成。

---

# 7. 从 token 到 logits 的完整总公式

忽略张量并行的分片写法，对输入 token 序列 $t$，首先得到：

$$
X_0=\operatorname{Embedding}(t)
$$

对于每一层 $l=0,1,\ldots,L-1$：

$$
N_l^{attn}=\operatorname{RMSNorm}_{in,l}(X_l)
$$

$$
Q_l=N_l^{attn}W_{Q,l}^{\mathsf T},\quad
K_l=N_l^{attn}W_{K,l}^{\mathsf T},\quad
V_l=N_l^{attn}W_{V,l}^{\mathsf T}
$$

当 `qkv_bias=False` 时：

$$
Q_l\leftarrow\operatorname{RMSNorm}_{Q,l}(Q_l),\qquad
K_l\leftarrow\operatorname{RMSNorm}_{K,l}(K_l)
$$

然后：

$$
\widetilde Q_l=\operatorname{RoPE}(Q_l,positions),\qquad
\widetilde K_l=\operatorname{RoPE}(K_l,positions)
$$

$$
A_l=
\operatorname{ConcatHeads}
\left[
\operatorname{Softmax}
\left(
\frac{\widetilde Q_l\widetilde K_l^{\mathsf T}}{\sqrt d}
+M_{causal}
\right)V_l
\right]
W_{O,l}^{\mathsf T}
$$

$$
Y_l=X_l+A_l
$$

$$
N_l^{mlp}=\operatorname{RMSNorm}_{post,l}(Y_l)
$$

$$
M_l=
\left[
\operatorname{SiLU}(N_l^{mlp}W_{gate,l}^{\mathsf T})
\odot
(N_l^{mlp}W_{up,l}^{\mathsf T})
\right]
W_{down,l}^{\mathsf T}
$$

$$
X_{l+1}=Y_l+M_l
$$

所有层结束后：

$$
H_{final}=\operatorname{RMSNorm}_{final}(X_L)
$$

最后：

$$
\boxed{
logits=H_{sample}W_{LM}^{\mathsf T}
}
$$

以上就是该项目 `qwen3.py` 从输入 token ID 到输出词表 logits 的完整计算主线。

---

# 8. Prefill 与 Decode 的计算差异总结

| 阶段 | 当前轮 Q | K/V 来源 | 是否写 KV Cache | logits 使用位置 |
|---|---|---|---|---|
| 普通 Prefill | 提示词中本轮需要计算的多个 token | 本轮生成的 K/V | 是 | 每条序列最后一个 Query |
| 命中前缀缓存的 Prefill | 未缓存的后缀 token | 已缓存前缀 K/V + 本轮后缀 K/V | 是 | 每条序列最后一个 Query |
| Decode | 每条序列通常一个新 token | KV Cache 中全部历史 K/V + 当前新 K/V | 是 | 当前 token |

无论走哪条路径，单个注意力输出的核心数学公式都仍然是：

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\mathsf T}{\sqrt d}+M_{causal}
\right)V
$$

不同点主要是本轮实际计算多少个 Q，以及 K/V 是来自当前投影结果还是来自分页 KV Cache。
