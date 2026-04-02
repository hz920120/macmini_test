import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super(SimpleSelfAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # 为每个头创建查询（Query）、键（Key）和值（Value）映射
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        # 输出投影层
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.size()

        # 计算 Q, K, V
        Q = self.query(x)  # (batch_size, seq_len, d_model)
        K = self.key(x)    # (batch_size, seq_len, d_model)
        V = self.value(x)  # (batch_size, seq_len, d_model)

        # 分割成多头
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_model // self.n_heads)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_model // self.n_heads)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_model // self.n_heads)

        Q = Q.transpose(1, 2)  # (batch_size, n_heads, seq_len, d_model // n_heads)
        K = K.transpose(1, 2)  # (batch_size, n_heads, seq_len, d_model // n_heads)
        V = V.transpose(1, 2)  # (batch_size, n_heads, seq_len, d_model // n_heads)

        # 计算注意力得分: Q和K的点积
        attention_scores = torch.matmul(Q, K.transpose(-1, -2))  # (batch_size, n_heads, seq_len, seq_len)

        # 使用softmax归一化得到注意力权重
        attention_weights = F.softmax(attention_scores / (self.d_model ** 0.5), dim=-1)

        # 将注意力权重与V相乘，得到输出
        attention_output = torch.matmul(attention_weights, V)  # (batch_size, n_heads, seq_len, d_model // n_heads)

        # 连接所有头
        attention_output = attention_output.transpose(1, 2)  # (batch_size, seq_len, n_heads, d_model // n_heads)
        attention_output = attention_output.contiguous().view(batch_size, seq_len, self.d_model)

        # 最终输出映射
        output = self.out(attention_output)  # (batch_size, seq_len, d_model)
        return output

# 测试自注意力模块
batch_size = 2
seq_len = 5
d_model = 8  # 假设embedding维度为8
n_heads = 2  # 使用2个注意力头

x = torch.rand(batch_size, seq_len, d_model)  # 随机输入
attention = SimpleSelfAttention(d_model, n_heads)
output = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)