
import torch

print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'Compute capability: {torch.cuda.get_device_capability(0)}')

# Test various GPU operations
print('\nTesting GPU operations...')

a = torch.randn(1000, 1000).cuda()
b = torch.randn(1000, 1000).cuda()
c = torch.matmul(a, b)
print(f'Matrix multiplication: {c.shape}')

# Test with smaller tensor
x = torch.tensor([1.0, 2.0, 3.0]).cuda()
y = x * 2
print(f'Element-wise multiplication: {y.cpu().numpy()}')

# Test sum operation
result = c.sum()
print(f'Sum operation: {result.item():.2f}')

# Test convolution (like in your model)
conv = torch.nn.Conv2d(1, 64, 3, padding=1).cuda()
test_img = torch.randn(4, 1, 64, 64).cuda()
output = conv(test_img)
print(f'Convolution: {output.shape}')

print('\nAll GPU operations successful! Your RTX 5090 is ready for training!')
