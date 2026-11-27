from nanovllm.engine.llm_engine import LLMEngine  # 导入包含完整推理流程的引擎类


# 作为直接继承推理引擎的简洁公开调用入口。
class LLM(LLMEngine):  # 通过继承把 LLMEngine 作为简洁的公开接口
    # 这里暂时不增加新逻辑：LLM 是给使用者调用的简短名称，具体工作由父类完成。
    pass  # 当前类不增加新逻辑，直接使用父类功能
