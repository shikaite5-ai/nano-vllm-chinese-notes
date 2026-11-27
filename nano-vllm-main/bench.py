import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
# from vllm import LLM, SamplingParams


# 构造基准请求、运行生成并统计推理吞吐率。
def main():
    # 固定随机种子让输入长度和 token 内容在多次测试中可复现。
    seed(0)  # 固定随机数序列让多次测试输入一致
    num_seqs = 256  # 设置本次基准的请求总数
    max_input_len = 1024  # 设置随机提示词允许的最大长度
    max_ouput_len = 1024  # 设置随机输出允许的最大长度

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")  # 展开用户目录得到本地模型路径
    llm = LLM(path, enforce_eager=False, max_model_len=4096)  # 启用 CUDA Graph 创建推理引擎

    # 两层列表推导式：生成 num_seqs 条输入，每条包含随机数量的 token ID。
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]  # 随机生成每条请求的 token ID 列表
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]  # 为每条请求随机生成采样参数
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    # 先做一次预热，避免把模型初始化和首次编译的时间计入性能测试。
    llm.generate(["Benchmark: "], SamplingParams())  # 先运行一条短请求完成模型预热
    t = time.time()  # 记录正式测试开始时间
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)  # 关闭进度条并执行整批生成
    t = (time.time() - t)  # 计算整批生成实际耗时
    total_tokens = sum(sp.max_tokens for sp in sampling_params)  # 累加所有请求计划生成的 token 数
    throughput = total_tokens / t  # 用 token 总数除以耗时得到吞吐率
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")  # 打印 token 数、耗时和每秒吞吐率


if __name__ == "__main__":  # 只有直接运行此文件时才进入基准测试
    main()  # 调用基准测试主函数
