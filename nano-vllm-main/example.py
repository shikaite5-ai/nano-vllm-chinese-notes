import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


# 演示如何创建引擎、提交提示词并输出生成结果。
def main():
    # tokenizer 负责在文字与整数 token ID 之间转换；模型只处理 token ID。
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")  # 展开用户目录得到本地模型路径
    tokenizer = AutoTokenizer.from_pretrained(path)  # 从模型目录创建分词器
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)  # 用单卡即时模式创建推理引擎

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)  # 设置本次生成的温度和最大长度
    prompts = [  # 创建两个原始文本问题
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    # chat template 把普通问题包装成模型训练时使用的对话格式。
    prompts = [  # 用列表推导式逐条转换提示词
        tokenizer.apply_chat_template(  # 调用分词器的聊天模板转换方法
            [{"role": "user", "content": prompt}],  # 把当前问题包装成用户消息
            tokenize=False,  # 要求先返回格式化文本而不是 token ID
            add_generation_prompt=True,  # 在末尾加入提示模型开始回答的标记
        )
        for prompt in prompts  # 遍历原始提示词并生成新列表
    ]
    outputs = llm.generate(prompts, sampling_params)  # 批量生成全部提示词的回答

    # zip 按位置配对输入与输出，便于逐条展示生成结果。
    for prompt, output in zip(prompts, outputs):  # 把每条输入与对应输出配对遍历
        print("\n")  # 先打印一个空行分隔不同结果
        print(f"Prompt: {prompt!r}")  # 打印格式化后的模型输入
        print(f"Completion: {output['text']!r}")  # 打印模型生成的回答文本


if __name__ == "__main__":  # 只有直接运行此文件时才进入示例
    main()  # 调用示例主函数
