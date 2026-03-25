import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

# 强制 CPU 运行
device = "cpu"

# 模型路径
model_path = "./Qwen3-0.6B\Qwen\Qwen3-0___6B"

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    trust_remote_code=True
).to(device).eval()

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)

# 流式输出（逐字显示）
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

# 你可以改这里的问题
messages = [
    {"role": "system", "content": "你是有用的AI助手"},
    {"role": "user", "content": "祝福一下成都东软学院"}
]

# 构造对话模板
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer([prompt], return_tensors="pt").to(device)

# 开始生成
print("Qwen3 回答：")
model.generate(
    **inputs,
    max_new_tokens=400,
    streamer=streamer
)