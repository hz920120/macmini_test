import torch
import time

# 检查 MPS 是否可用
if not torch.backends.mps.is_available():
    print("❌ MPS 不可用，请检查环境")
    exit()

# 设备
cpu_device = torch.device("cpu")
mps_device = torch.device("mps")

# 构造一个简单模型
model = torch.nn.Sequential(
    torch.nn.Linear(1024, 2048),
    torch.nn.ReLU(),
    torch.nn.Linear(2048, 1024),
)

# 随机数据
x_cpu = torch.randn(4096, 1024)
y_cpu = torch.randn(4096, 1024)

# 拷贝到 MPS
x_mps = x_cpu.to(mps_device)
y_mps = y_cpu.to(mps_device)

# ===== CPU 测试 =====
model_cpu = model.to(cpu_device)
optimizer_cpu = torch.optim.SGD(model_cpu.parameters(), lr=0.01)

start = time.time()
for _ in range(500):
    optimizer_cpu.zero_grad()
    out = model_cpu(x_cpu)
    loss = ((out - y_cpu) ** 2).mean()
    loss.backward()
    optimizer_cpu.step()
cpu_time = time.time() - start

# ===== MPS 测试 =====
model_mps = model.to(mps_device)
optimizer_mps = torch.optim.SGD(model_mps.parameters(), lr=0.01)

# ⚠️ 预热（很重要）
# for _ in range(10):
#     out = model_mps(x_mps)

start = time.time()
for _ in range(500):
    optimizer_mps.zero_grad()
    out = model_mps(x_mps)
    loss = ((out - y_mps) ** 2).mean()
    loss.backward()
    optimizer_mps.step()

# ⚠️ MPS 需要同步（关键）
torch.mps.synchronize()

mps_time = time.time() - start

# ===== 输出结果 =====
print(f"CPU time: {cpu_time:.4f} 秒")
print(f"MPS time: {mps_time:.4f} 秒")
print(f"加速比: {cpu_time / mps_time:.2f}x")