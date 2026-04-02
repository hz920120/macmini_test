import numpy as np
np.random.seed(0)


class MLP:
    def __init__(self, input_size = 768, hidden_size = 512, output_size = 10):
        self.W1 = np.random.rand(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.rand(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
    

    def relu(self, x):
        return np.maximum(0, x)
    
    def relu_grad(self, x):
        return (x > 0).astype(float)
    
    def loss(self, pred, gt):
        return np.mean((pred - gt) ** 2)

    def forward(self, x):
        self.x = x
        self.z1 = x @ self.W1 + self.b1
        self.h = self.relu(self.z1)
        self.z2 = self.h @ self.W2 + self.b2
        pred = self.z2
        return pred

    def backward(self, pred, gt):
        N = pred.shape[0]
        dy = 2 * (pred - gt) * N
        self.dW2 = self.h.T @ dy
        dh = dy @ self.W2.T
        self.db2 = np.sum(dy, axis=0, keepdims=True)

        dz1 = dh * self.relu_grad(self.z1)

        self.dW1 = self.x.T @ dz1
        self.db1 = np.sum(dz1, axis=0, keepdims=True)

    def step(self, lr=0.0001):
        self.W2 = self.W2 - self.dW2 * lr
        self.b2 = self.b2 - self.db2 * lr
        self.W1 = self.W1 - self.dW1 * lr
        self.b1 = self.b1 - self.db1 * lr

def main():
    N = 200
    x = np.random.uniform(-3, 3, (N, 1))
    y = np.sin(x)

    model = MLP(1, 768, 1)
    lr = 1e-6
    epochs = 50000

    for ep in range(epochs):
        y_pred = model.forward(x)
        loss = model.loss(y_pred, y)
        model.backward(y_pred, y)
        model.step(lr)
        if ep % 500 == 0:
            print(f"ep : {ep} ------ loss: {loss}")
    print(1)


if __name__ == "__main__":
    main()