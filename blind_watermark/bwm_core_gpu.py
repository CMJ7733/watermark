"""
GPU加速版本的盲水印核心算法
使用PyTorch MPS (Metal Performance Shaders) 加速
适用于Apple Silicon (M1/M2/M3)
"""
import numpy as np
import torch
import cv2
from scipy.fftpack import dct, idct

# 检测MPS可用性
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("使用MPS GPU加速")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("使用CUDA GPU加速")
else:
    device = torch.device("cpu")
    print("使用CPU计算")

class GPUAcceleratedWatermark:
    """GPU加速的水印处理类"""

    def __init__(self):
        self.device = device

    def batch_dct2(self, blocks):
        """批量2D DCT变换

        Args:
            blocks: numpy array, shape (N, H, W) or (N, H, W, C)

        Returns:
            DCT系数, 与输入相同shape
        """
        # DCT目前使用CPU（scipy），但可以批量处理减少循环开销
        # 未来可用torch-dct替代
        if len(blocks.shape) == 3:
            # (N, H, W)
            result = np.zeros_like(blocks)
            for i in range(len(blocks)):
                result[i] = dct(dct(blocks[i].T, norm='ortho').T, norm='ortho')
        else:
            # (N, H, W, C)
            result = np.zeros_like(blocks)
            for i in range(len(blocks)):
                for c in range(blocks.shape[3]):
                    result[i, :, :, c] = dct(dct(blocks[i, :, :, c].T, norm='ortho').T, norm='ortho')
        return result

    def batch_idct2(self, blocks):
        """批量2D IDCT变换"""
        if len(blocks.shape) == 3:
            result = np.zeros_like(blocks)
            for i in range(len(blocks)):
                result[i] = idct(idct(blocks[i].T, norm='ortho').T, norm='ortho')
        else:
            result = np.zeros_like(blocks)
            for i in range(len(blocks)):
                for c in range(blocks.shape[3]):
                    result[i, :, :, c] = idct(idct(blocks[i, :, :, c].T, norm='ortho').T, norm='ortho')
        return result

    def batch_svd_gpu(self, blocks):
        """GPU加速的批量SVD分解

        Args:
            blocks: numpy array, shape (N, H, W)

        Returns:
            U, S, V: SVD分解结果
        """
        # 转为PyTorch张量并移到GPU
        blocks_tensor = torch.from_numpy(blocks).float().to(self.device)

        # 批量SVD
        U, S, Vt = torch.linalg.svd(blocks_tensor)

        # 转回numpy
        return U.cpu().numpy(), S.cpu().numpy(), Vt.cpu().numpy()

    def batch_svd_reconstruct_gpu(self, U, S, V):
        """GPU加速的批量SVD重构

        Args:
            U, S, V: SVD分解结果

        Returns:
            重构的矩阵
        """
        U_tensor = torch.from_numpy(U).float().to(self.device)
        S_tensor = torch.from_numpy(S).float().to(self.device)
        V_tensor = torch.from_numpy(V).float().to(self.device)

        # 批量矩阵乘法
        # result = U @ diag(S) @ V
        result = torch.matmul(U_tensor * S_tensor.unsqueeze(-2), V_tensor)

        return result.cpu().numpy()

    def embed_watermark_gpu(self, blocks, watermark_bits, d1=36):
        """GPU加速的水印嵌入

        Args:
            blocks: DCT块, shape (N, 4, 4)
            watermark_bits: 水印bits, shape (N,)
            d1: 量化步长

        Returns:
            嵌入水印后的blocks
        """
        # SVD分解
        U, S, V = self.batch_svd_gpu(blocks)

        # 修改奇异值（在CPU上进行，因为是简单运算）
        for i in range(len(S)):
            wm_bit = watermark_bits[i % len(watermark_bits)]
            S[i, 0] = (S[i, 0] // d1 + 0.25 + 0.5 * wm_bit) * d1

        # SVD重构
        modified_blocks = self.batch_svd_reconstruct_gpu(U, S, V)

        return modified_blocks

    def extract_watermark_gpu(self, blocks, d1=36):
        """GPU加速的水印提取

        Args:
            blocks: DCT块, shape (N, 4, 4)
            d1: 量化步长

        Returns:
            提取的水印bits, shape (N,)
        """
        # SVD分解
        U, S, V = self.batch_svd_gpu(blocks)

        # 提取水印bits
        watermark_bits = np.zeros(len(S))
        for i in range(len(S)):
            watermark_bits[i] = (S[i, 0] % d1 > d1 / 2) * 1

        return watermark_bits

# 性能测试函数
def benchmark_gpu_vs_cpu():
    """对比GPU和CPU性能"""
    print("GPU vs CPU 性能对比测试")
    print("-" * 40)

    # 创建测试数据
    num_blocks = 1000
    test_blocks = np.random.randn(num_blocks, 4, 4).astype(np.float32)

    gpu_wm = GPUAcceleratedWatermark()

    # GPU测试
    import time
    start = time.time()
    U_gpu, S_gpu, V_gpu = gpu_wm.batch_svd_gpu(test_blocks)
    gpu_time = time.time() - start

    # CPU测试
    start = time.time()
    for i in range(num_blocks):
        U, S, V = np.linalg.svd(test_blocks[i])
    cpu_time = time.time() - start

    print(f"处理 {num_blocks} 个4x4块的SVD:")
    print(f"  CPU时间: {cpu_time:.3f}秒")
    print(f"  GPU时间: {gpu_time:.3f}秒")
    print(f"  加速比: {cpu_time/gpu_time:.2f}x")
    print("-" * 40)

if __name__ == '__main__':
    benchmark_gpu_vs_cpu()
