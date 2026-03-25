# 案例 2 ：开源⼤语⾔模型 Qwen1.5 的使⽤

## 案例介绍

### 作为开源⼤语⾔模型学习案例，考虑到不同学习者的硬件条件不同，决定使⽤ Qwen1.5-0.5B 模型权重作为学习模型， 其参数量仅有 5 亿个参数，能在普通的个⼈电脑上运⾏。通过本案，可以学习到如何加载和使⽤⼀个⼤语⾔模型，如何 使⽤⼤语⾔模型构建⼀个对话应⽤，以及了解⼀个 ChatBot 应⽤的构建逻辑等内容。

## 案例准备

- 下载 Qwen1.5-0.5B 模型权重⽂件：
  - ⼿动进⾏下载：打开 https://www.modelscope.cn/models/qwen/Qwen1.5-0.5B-Chat/files ，下载所有的⽂件，并保存到你的本地⽬ 录 Qwen1.5-0.5B-Chat ；
  - 使⽤ modelscope 进⾏下载

```
from modelscope import snapshot_download
model_dir = snapshot_download('qwen/Qwen1.5-0.5B-Chat',
                              cache_dir='/qwen_env/Qwen1.5-0.5B-Chat\model')
```

## 案例目的

- 如何使⽤开源⼤语⾔模型：例如如何加载模型权重， tokenizer ，推理
- 如何使⽤⼤语⾔模型进⾏构建⼀个应⽤
-   了解⼀个 ChatBot 应⽤的构建逻辑

## 案例实现

- Qwen1.5-0.5B 的加载以及推理

  ```
  from transformers import AutoModelForCausalLM, AutoTokenizer
  import torch
  
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  model_path = "D:\PythonProject\PythonProject\qw\qwen_env\Qwen1.5-0.5B-Chat\model\qwen\Qwen1.5-0.5B-Chat"
  ```

- 加载模型参数和 tokenizer

  ```
  model = AutoModelForCausalLM.from_pretrained(
      model_path,
      torch_dtype="auto",
      device_map="auto"
  )
  tokenizer = AutoTokenizer.from_pretrained(model_path)
  ```

- 定义提⽰语（ prompt ）

  ```
  prompt = "简单介绍一下成都东软学院"
  messages = [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": prompt}
  ]
  ```

- 将提⽰语 messages 转换为⼀个格式化的对话字符串 text ，并将 text 转化为张量格式

  ```
  text = tokenizer.apply_chat_template(
      messages,
      tokenize=False,
      add_generation_prompt=True
  )
  
  model_inputs = tokenizer([text], return_tensors="pt").to(device)
  ```

- 使⽤ generate() 函数⽣成内容，并保留⽣成的内容

```
generated_ids = model.generate(
    model_inputs.input_ids,
    max_new_tokens=512
)

generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
```

### 结果

![屏幕截图 2026-03-25 143709.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-25%20143709.png)

## 案例3 ：使⽤ Qwen1.5-0.5B 构建⼀个 ChatBot

### 案例实现

- 进⼊ Qwen1.5 项⽬⽂件夹，打开 Qwen1.5/examples/demo/web_demo.py ⽂件，环境需要安装 gradio （ pip  install gradio ）

- ）找到 15 ⾏代码 : DEFAULT_CKPT_PATH = 'Qwen/Qwen1.5-7B-Chat' 将其值修改为 Qwen1.5-0.5B 模型的实际路径

  ```
  # Copyright (c) Alibaba Cloud.
  #
  # This source code is licensed under the license found in the
  # LICENSE file in the root directory of this source tree.
  
  """A simple web interactive chat demo based on gradio."""
  
  from argparse import ArgumentParser
  from threading import Thread
  
  import gradio as gr
  import torch
  from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
  
  DEFAULT_CKPT_PATH = "D:\PythonProject\PythonProject\qw\qwen_env\Qwen1.5-0.5B-Chat\model\qwen\Qwen1.5-0.5B-Chat"
  
  
  def _get_args():
      parser = ArgumentParser()
      parser.add_argument("-c", "--checkpoint-path", type=str, default=DEFAULT_CKPT_PATH,
                          help="Checkpoint name or path, default to %(default)r")
      parser.add_argument("--cpu-only", action="store_true", help="Run demo with CPU only")
  
      parser.add_argument("--share", action="store_true", default=False,
                          help="Create a publicly shareable link for the interface.")
      parser.add_argument("--inbrowser", action="store_true", default=False,
                          help="Automatically launch the interface in a new tab on the default browser.")
      parser.add_argument("--server-port", type=int, default=8003,
                          help="Demo server port.")
      parser.add_argument("--server-name", type=str, default="127.0.0.1",
                          help="Demo server name.")
  
      args = parser.parse_args()
      return args
  
  
  def _load_model_tokenizer(args):
      tokenizer = AutoTokenizer.from_pretrained(
          args.checkpoint_path,
          # resume_download=True,   # 删除此行
      )
  
      if args.cpu_only:
          device_map = "cpu"
      else:
          device_map = "auto"
  
      model = AutoModelForCausalLM.from_pretrained(
          args.checkpoint_path,
          torch_dtype="auto",
          device_map=device_map,
          # resume_download=True,   # 删除此行
      ).eval()
      model.generation_config.max_new_tokens = 2048   # For chat.
  
      return model, tokenizer
  
  
  def _chat_stream(model, tokenizer, query, history):
      conversation = [
          {'role': 'system', 'content': 'You are a helpful assistant.'},
      ]
  
      # 安全处理历史记录
      if history:
          for h in history:
              # 确保历史记录是元组且有两个元素
              if isinstance(h, (tuple, list)) and len(h) == 2:
                  user_msg, assistant_msg = h[0], h[1]
                  # 确保内容是字符串且非空（空字符串允许，但避免 None）
                  if user_msg is None:
                      user_msg = ""
                  if assistant_msg is None:
                      assistant_msg = ""
                  # 确保是字符串类型
                  if not isinstance(user_msg, str):
                      user_msg = str(user_msg)
                  if not isinstance(assistant_msg, str):
                      assistant_msg = str(assistant_msg)
                  conversation.append({'role': 'user', 'content': user_msg})
                  conversation.append({'role': 'assistant', 'content': assistant_msg})
              else:
                  # 如果格式不正确，跳过该条记录
                  continue
  
      # 添加当前用户查询
      if query is None:
          query = ""
      if not isinstance(query, str):
          query = str(query)
      conversation.append({'role': 'user', 'content': query})
  
      # 返回 BatchEncoding，包含 input_ids 和 attention_mask
      inputs = tokenizer.apply_chat_template(
          conversation,
          add_generation_prompt=True,
          return_tensors='pt',
      )
      # 将 BatchEncoding 移动到模型设备
      inputs = inputs.to(model.device)
  
      streamer = TextIteratorStreamer(
          tokenizer=tokenizer,
          skip_prompt=True,
          timeout=60.0,
          skip_special_tokens=True
      )
  
      generation_kwargs = dict(
          input_ids=inputs.input_ids,
          attention_mask=inputs.attention_mask,
          streamer=streamer,
          # max_new_tokens=2048,   # 可选：限制生成长度
          # temperature=0.7,
          # do_sample=True,
      )
  
      thread = Thread(target=model.generate, kwargs=generation_kwargs)
      thread.start()
  
      for new_text in streamer:
          yield new_text
  
  
  def _gc():
      import gc
      gc.collect()
      if torch.cuda.is_available():
          torch.cuda.empty_cache()
  
  
  def _launch_demo(args, model, tokenizer):
  
      def predict(_query, _chatbot, _task_history):
          print(f"User: {_query}")
          _chatbot.append((_query, ""))
          full_response = ""
          response = ""
          for new_text in _chat_stream(model, tokenizer, _query, history=_task_history):
              response += new_text
              _chatbot[-1] = (_query, response)
  
              yield _chatbot
              full_response = response
  
          print(f"History: {_task_history}")
          _task_history.append((_query, full_response))
          print(f"Qwen1.5-Chat: {full_response}")
  
      def regenerate(_chatbot, _task_history):
          if not _task_history:
              yield _chatbot
              return
          item = _task_history.pop(-1)
          _chatbot.pop(-1)
          yield from predict(item[0], _chatbot, _task_history)
  
      def reset_user_input():
          return gr.update(value="")
  
      def reset_state(_chatbot, _task_history):
          _task_history.clear()
          _chatbot.clear()
          _gc()
          return _chatbot
  
      with gr.Blocks() as demo:
          gr.Markdown("""\
  <p align="center"><img src="https://qianwen-res.oss-accelerate-overseas.aliyuncs.com/logo_qwen1.5.jpg" style="height: 80px"/><p>""")
          gr.Markdown("""<center><font size=8>Qwen1.5-Chat Bot</center>""")
          gr.Markdown(
              """\
  <center><font size=3>This WebUI is based on Qwen1.5-Chat, developed by Alibaba Cloud. \
  (本WebUI基于Qwen1.5-Chat打造，实现聊天机器人功能。)</center>""")
          gr.Markdown("""\
  <center><font size=4>
  Qwen1.5-7B <a href="https://modelscope.cn/models/qwen/Qwen1.5-7B/summary">🤖 </a> |
  <a href="https://huggingface.co/Qwen/Qwen1.5-7B">🤗</a>&nbsp ｜
  Qwen1.5-7B-Chat <a href="https://modelscope.cn/models/qwen/Qwen1.5-7B-Chat/summary">🤖 </a> |
  <a href="https://huggingface.co/Qwen/Qwen1.5-7B-Chat">🤗</a>&nbsp ｜
  Qwen1.5-14B <a href="https://modelscope.cn/models/qwen/Qwen1.5-14B/summary">🤖 </a> |
  <a href="https://huggingface.co/Qwen/Qwen1.5-14B">🤗</a>&nbsp ｜
  Qwen1.5-14B-Chat <a href="https://modelscope.cn/models/qwen/Qwen1.5-14B-Chat/summary">🤖 </a> |
  <a href="https://huggingface.co/Qwen/Qwen1.5-14B-Chat">🤗</a>&nbsp ｜
  &nbsp<a href="https://github.com/QwenLM/Qwen1.5">Github</a></center>""")
  
          chatbot = gr.Chatbot(label='Qwen1.5-Chat', elem_classes="control-height")
          query = gr.Textbox(lines=2, label='Input')
          task_history = gr.State([])
  
          with gr.Row():
              empty_btn = gr.Button("🧹 Clear History (清除历史)")
              submit_btn = gr.Button("🚀 Submit (发送)")
              regen_btn = gr.Button("🤔️ Regenerate (重试)")
  
          submit_btn.click(predict, [query, chatbot, task_history], [chatbot], show_progress=True)
          submit_btn.click(reset_user_input, [], [query])
          empty_btn.click(reset_state, [chatbot, task_history], outputs=[chatbot], show_progress=True)
          regen_btn.click(regenerate, [chatbot, task_history], [chatbot], show_progress=True)
  
          gr.Markdown("""\
  <font size=2>Note: This demo is governed by the original license of Qwen1.5. \
  We strongly advise users not to knowingly generate or allow others to knowingly generate harmful content, \
  including hate speech, violence, pornography, deception, etc. \
  (注：本演示受Qwen1.5的许可协议限制。我们强烈建议，用户不应传播及不应允许他人传播以下内容，\
  包括但不限于仇恨言论、暴力、色情、欺诈相关的有害信息。)""")
  
      demo.queue().launch(
          share=args.share,
          inbrowser=args.inbrowser,
          server_port=args.server_port,
          server_name=args.server_name,
      )
  
  
  def main():
      args = _get_args()
  
      model, tokenizer = _load_model_tokenizer(args)
  
      _launch_demo(args, model, tokenizer)
  
  
  if __name__ == '__main__':
      main()
  ```

- 接着直接运⾏ web_demo.py ⽂件： python web_demo.py 然后再浏览器中输⼊ :localhost:8000 ，就可以在对话框中进⾏对话，如图

![屏幕截图 2026-03-25 144419.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-25%20144419.png)

## 案例4 ：Qwen2.5 版本

### 案例实现

- 步骤和Qwen1.5版本相同

  ```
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
  ```

### 结果
![屏幕截图 2026-03-25 144727.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-25%20144727.png)

## 案例5： Qwen3.0版本

### 案例实现

- 步骤和Qwen1.5版本相同

```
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
```

### 结果
![屏幕截图 2026-03-25 145018.png](tupian/%E5%B1%8F%E5%B9%95%E6%88%AA%E5%9B%BE%202026-03-25%20145018.png)
