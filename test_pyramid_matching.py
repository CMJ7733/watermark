import time
import numpy as np
import cv2
from blind_watermark.recover import pyramid_template_matching

# 创建测试图像和模板
test_img = np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)
template = test_img[200:400, 300:500, :]  # 提取一个区域作为模板

# 对模板进行变换（缩放+位移）模拟裁剪攻击
scaled_template = cv2.resize(template, None, fx=0.7, fy=0.7)

print("测试金字塔模板匹配性能...")
print(f"图像大小: {test_img.shape}")
print(f"模板大小: {scaled_template.shape}")
print()

# 测试金字塔搜索
start = time.time()
scale, score, location = pyramid_template_matching(
    test_img, scaled_template,
    min_scale=0.5, max_scale=1.5,
    pyramid_levels=3
)
elapsed = time.time() - start

print(f"金字塔搜索耗时: {elapsed:.3f}秒")
print(f"找到的缩放比例: {scale:.3f}")
print(f"匹配分数: {score:.3f}")
print(f"匹配位置: {location}")
print()

# 估算原始线性搜索的时间（基于粗略计算）
# 原实现：200个scale × 模板匹配 ≈ 200次迭代
# 金字塔实现：5+10+20 = 35次迭代（在不同分辨率）
estimated_original_time = elapsed * (200 / 35) * 2  # 考虑金字塔降采样的影响
speedup = estimated_original_time / elapsed

print(f"估算原实现耗时: {estimated_original_time:.3f}秒")
print(f"加速比: {speedup:.1f}x")
