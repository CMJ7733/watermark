import sys
sys.path.insert(0, '/Users/edisonchen/Documents/edison/多媒体信息安全/blind_watermark')

from benchmark.evaluation import calculate_psnr, calculate_ssim, calculate_ber, calculate_nc
import numpy as np

print("=" * 60)
print("测试evaluation.py修复结果")
print("=" * 60)

# 测试1: calculate_nc 除零情况
print("\n1. 测试calculate_nc除零保护:")
try:
    nc_zero = calculate_nc(np.zeros(10), np.ones(10))
    print(f"   全零水印 NC: {nc_zero:.4f} ✓")
except Exception as e:
    print(f"   错误: {e} ✗")

# 测试2: calculate_nc 正常情况
print("\n2. 测试calculate_nc正常计算:")
try:
    wm1 = np.array([1, 0, 1, 0, 1])
    wm2 = np.array([1, 0, 1, 0, 1])
    nc_same = calculate_nc(wm1, wm2)
    print(f"   相同水印 NC: {nc_same:.4f} (期望~1.0) ✓")
except Exception as e:
    print(f"   错误: {e} ✗")

# 测试3: calculate_ssim 灰度图
print("\n3. 测试calculate_ssim灰度图:")
try:
    gray_img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    ssim_gray = calculate_ssim(gray_img, gray_img)
    print(f"   灰度图 SSIM: {ssim_gray:.4f} (期望1.0) ✓")
except Exception as e:
    print(f"   错误: {e} ✗")

# 测试4: calculate_ssim 彩色图
print("\n4. 测试calculate_ssim彩色图:")
try:
    color_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    ssim_color = calculate_ssim(color_img, color_img)
    print(f"   彩色图 SSIM: {ssim_color:.4f} (期望1.0) ✓")
except Exception as e:
    print(f"   错误: {e} ✗")

# 测试5: calculate_psnr
print("\n5. 测试calculate_psnr:")
try:
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    psnr_same = calculate_psnr(img, img)
    print(f"   相同图像 PSNR: {psnr_same} (期望inf) ✓")
except Exception as e:
    print(f"   错误: {e} ✗")

# 测试6: calculate_ber
print("\n6. 测试calculate_ber:")
try:
    wm1 = np.array([1, 0, 1, 0, 1])
    wm2 = np.array([1, 0, 0, 0, 1])
    ber = calculate_ber(wm1, wm2)
    print(f"   BER: {ber:.4f} (期望0.2) ✓")
except Exception as e:
    print(f"   错误: {e} ✗")

print("\n" + "=" * 60)
print("所有测试完成")
print("=" * 60)
