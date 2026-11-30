import torch

# Check PyTorch version and GPU availability
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA (GPU) available: {torch.cuda.is_available()}")

# Create two simple tensors and multiply them
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
y = torch.tensor([[2.0, 0.0], [1.0, 2.0]])
result = torch.matmul(x, y)

print("\nMatrix multiplication result:")
print(result)