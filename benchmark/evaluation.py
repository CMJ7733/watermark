import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim


def calculate_psnr(img1, img2):
    """计算峰值信噪比 (PSNR)"""
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return psnr


def calculate_ssim(img1, img2):
    """计算结构相似度 (SSIM)"""
    # 检查是否为灰度图
    if len(img1.shape) == 2:
        return ssim(img1, img2)
    else:
        # 彩色图使用channel_axis参数（multichannel已弃用）
        return ssim(img1, img2, channel_axis=2)


def calculate_ber(wm_original, wm_extracted):
    """计算位错误率 (BER)"""
    if len(wm_original) != len(wm_extracted):
        return 1.0
    errors = np.sum(wm_original != wm_extracted)
    return errors / len(wm_original)


def calculate_nc(wm_original, wm_extracted):
    """计算归一化相关系数 (NC)"""
    wm1 = wm_original.flatten().astype(float)
    wm2 = wm_extracted.flatten().astype(float)

    norm1 = np.sqrt(np.sum(wm1**2))
    norm2 = np.sqrt(np.sum(wm2**2))

    # 防止除零错误
    if norm1 == 0 or norm2 == 0:
        return 0.0

    nc = np.sum(wm1 * wm2) / (norm1 * norm2)
    return np.clip(nc, -1.0, 1.0)  # 限制在[-1, 1]范围
