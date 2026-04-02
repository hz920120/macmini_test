import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleTransformerModel(nn.Module):
    def __init__(self, d_model=512, n_heads=8, n_layers=6):
        super(SimpleTransformerModel, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.embedding = nn.Embedding(10000, d_model)  # 假设词汇表大小为10000
        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads) for _ in range(n_layers)
        ])
        self.fc_out = nn.Linear(d_model, 10000)  # 输出为词汇表大小

    def forward(self, x, memory_cache=None):
        # x 是输入的token索引，shape: (batch_size, seq_len)
        # memory_cache 是 KV Cache, shape: (batch_size, n_layers, seq_len, d_model)
        
        # 词嵌入
        x = self.embedding(x)
        
        # 如果没有缓存，则初始化缓存
        if memory_cache is None:
            memory_cache = [None] * self.n_layers
        
        # 遍历每一层Transformer
        for i, transformer_block in enumerate(self.transformer_blocks):
            # 如果有缓存，就直接用缓存，不计算Key和Value
            if memory_cache[i] is not None:
                memory = memory_cache[i]
                x = transformer_block(x, memory)
            else:
                x = transformer_block(x)

            # 更新当前层的KV缓存
            memory_cache[i] = x
        
        # 输出层
        out = self.fc_out(x)
        return out, memory_cache

# 测试代码
model = SimpleTransformerModel()
input_seq = torch.randint(0, 10000, (1, 10))  # 假设输入10个token
memory_cache = None

# 第一次生成
output, memory_cache = model(input_seq, memory_cache)

# 第二次生成（接着上一次的缓存生成下一个token）
new_input = torch.randint(0, 10000, (1, 1))  # 假设输入1个新token
output, memory_cache = model(new_input, memory_cache)