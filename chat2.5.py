
import torch
from transformers import (
AutoModelForCausalLM,
AutoTokenizer,
TextStreamer
)

# 强制指定CPU运行
device = "cpu"
torch_dtype = torch.float32

# 模型加载
model_path = "./Qwen2.5-0.5B-Instruct/qwen/Qwen2___5-0___5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
model_path,
torch_dtype=torch_dtype,
trust_remote_code=True
).to(device).eval()

# 分词器配置
tokenizer = AutoTokenizer.from_pretrained(
model_path,
padding_side='left',
trust_remote_code=True
)
special_tokens = {
"additional_special_tokens": ["<|im_start|>", "<|im_end|>"],
"pad_token": "<|extra_1|>"
}
tokenizer.add_special_tokens(special_tokens)
model.resize_token_embeddings(len(tokenizer))

# 流式输出配置
streamer = TextStreamer(
tokenizer,
skip_prompt=True,
skip_special_tokens=True
)

# 对话模板构建
messages = [
{"role": "system", "content": "你是有帮助的AI助手"},
{"role": "user", "content": "简单评价一下成都东软学院"}
]

prompt = tokenizer.apply_chat_template(
messages,
tokenize=False,
add_generation_prompt=True
)

# 生成参数设置
generation_config = {
"max_new_tokens": 400,
"temperature": 0.7,
"top_p": 0.9,
"repetition_penalty": 1.1,
"do_sample": True,
"eos_token_id": tokenizer.encode("<|im_end|>")[0],
"streamer": streamer
}

# 执行生成
input_ids = tokenizer(
[prompt],
return_tensors="pt"
).to(model.device)

print("生成结果:")
try:
    _ = model.generate(
    **input_ids,
    **generation_config
    )
    print("\n生成完成。")
except Exception as e:
    print(f"生成过程中出现错误: {e}")