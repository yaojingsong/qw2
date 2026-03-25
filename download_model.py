

from modelscope import snapshot_download
model_dir = snapshot_download('qwen/Qwen1.5-0.5B-Chat',
                              cache_dir='/qwen_env/Qwen1.5-0.5B-Chat\model')



from modelscope import snapshot_download

# 下载 Qwen2.5 最小版模型
model_dir = snapshot_download(
    "qwen/Qwen2.5-0.5B-Instruct",
    cache_dir="./Qwen2.5-0.5B-Instruct"
)
print("模型下载完成！路径：", model_dir)


from modelscope import snapshot_download

# 下载 Qwen3-0.6B-Instruct 模型（最小的Qwen3版本）
model_dir = snapshot_download(
    'Qwen/Qwen3-0.6B',           # Qwen3模型ID
    cache_dir='./Qwen3-0.6B'     # 指定下载目录
)

print(f"模型已下载到: {model_dir}")