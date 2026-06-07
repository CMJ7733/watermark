import cv2
import numpy as np

import functools


# 一个帮助缓存化加速的类，引入事实上的全局变量
class MyValues:
    def __init__(self):
        self.idx = 0
        self.image, self.template = None, None

    def set_val(self, image, template):
        self.idx += 1
        self.image, self.template = image, template


my_value = MyValues()


@functools.lru_cache(maxsize=None, typed=False)
def match_template(w, h, idx):
    image, template = my_value.image, my_value.template
    resized = cv2.resize(template, dsize=(w, h))
    scores = cv2.matchTemplate(image, resized, cv2.TM_CCOEFF_NORMED)
    ind = np.unravel_index(np.argmax(scores, axis=None), scores.shape)
    return ind, scores[ind]


def match_template_by_scale(scale):
    image, template = my_value.image, my_value.template
    w, h = round(template.shape[1] * scale), round(template.shape[0] * scale)
    ind, score = match_template(w, h, idx=my_value.idx)
    return ind, score, scale


def build_image_pyramid(img, levels=3):
    """构建图像金字塔

    通过逐层下采样构建图像金字塔，用于加速模板匹配。
    金字塔从粗到细排列，最粗糙的图像在索引0，原始图像在最后。

    Args:
        img: 输入图像（灰度或彩色）
        levels: 金字塔层数，默认3层

    Returns:
        pyramid: 图像金字塔列表 [最粗层(1/4), 中层(1/2), 原图]

    Example:
        对于一个640x480的图像，3层金字塔为：
        - pyramid[0]: 160x120 (1/4分辨率，快速粗搜索)
        - pyramid[1]: 320x240 (1/2分辨率，中等精度)
        - pyramid[2]: 640x480 (原分辨率，精确匹配)
    """
    pyramid = [img]
    for i in range(levels - 1):
        img = cv2.pyrDown(img)
        pyramid.append(img)
    return pyramid[::-1]  # 返回从粗到细的顺序


def pyramid_template_matching(img, template, min_scale=0.5, max_scale=2.0, pyramid_levels=3):
    """使用图像金字塔优化的模板匹配

    采用粗到细的三阶段搜索策略，大幅减少计算量：
    1. 粗层快速搜索：在低分辨率图像上进行稀疏采样（5个scale点）
    2. 中层精炼搜索：在中等分辨率上缩小范围到±20%（10个scale点）
    3. 全分辨率精确搜索：在原始分辨率上最终精炼±10%（20个scale点）

    相比线性搜索200个点，金字塔方法只需35个点（5+10+20），速度提升约6倍。

    Args:
        img: 搜索图像（灰度）
        template: 模板图像（灰度）
        min_scale: 最小缩放比例
        max_scale: 最大缩放比例
        pyramid_levels: 金字塔层数（建议3层）

    Returns:
        best_scale: 最佳匹配的缩放比例
        best_score: 最佳匹配分数（归一化相关系数）
        best_location: 最佳匹配位置 (x, y)

    优化原理：
        - 低分辨率图像的模板匹配速度快（像素数减少75%）
        - 粗层确定大致范围后，细层只需在小范围内搜索
        - 避免在全分辨率上进行大量无效计算
    """
    # 构建图像金字塔
    img_pyramid = build_image_pyramid(img, pyramid_levels)
    template_pyramid = build_image_pyramid(template, pyramid_levels)

    # 第1阶段：在最粗层快速搜索大致范围
    # 使用1/4分辨率，5个采样点，快速排除明显不匹配的scale
    coarse_img = img_pyramid[0]
    coarse_template = template_pyramid[0]

    coarse_scales = np.linspace(min_scale, max_scale, 5)
    best_coarse_scale = None
    best_coarse_score = -1

    for scale in coarse_scales:
        h, w = coarse_template.shape[:2]
        if h * scale < 2 or w * scale < 2:
            continue
        resized_template = cv2.resize(coarse_template,
                                     (int(w * scale), int(h * scale)))
        if resized_template.shape[0] > coarse_img.shape[0] or \
           resized_template.shape[1] > coarse_img.shape[1]:
            continue

        result = cv2.matchTemplate(coarse_img, resized_template, cv2.TM_CCOEFF_NORMED)
        _, score, _, _ = cv2.minMaxLoc(result)

        if score > best_coarse_score:
            best_coarse_score = score
            best_coarse_scale = scale

    # 第2阶段：在中间层精炼搜索（缩小范围到±20%）
    # 使用1/2分辨率，10个采样点，在粗搜索结果附近精炼
    if pyramid_levels >= 2 and best_coarse_scale is not None:
        medium_img = img_pyramid[1]
        medium_template = template_pyramid[1]

        # 精炼搜索范围：在粗搜索结果的±20%范围内
        scale_range = (max_scale - min_scale) * 0.2
        refined_min = max(min_scale, best_coarse_scale - scale_range)
        refined_max = min(max_scale, best_coarse_scale + scale_range)
        refined_scales = np.linspace(refined_min, refined_max, 10)

        best_medium_scale = best_coarse_scale
        best_medium_score = -1

        for scale in refined_scales:
            h, w = medium_template.shape[:2]
            if h * scale < 2 or w * scale < 2:
                continue
            resized_template = cv2.resize(medium_template,
                                         (int(w * scale), int(h * scale)))
            if resized_template.shape[0] > medium_img.shape[0] or \
               resized_template.shape[1] > medium_img.shape[1]:
                continue

            result = cv2.matchTemplate(medium_img, resized_template, cv2.TM_CCOEFF_NORMED)
            _, score, _, _ = cv2.minMaxLoc(result)

            if score > best_medium_score:
                best_medium_score = score
                best_medium_scale = scale

        best_coarse_scale = best_medium_scale

    # 第3阶段：在全分辨率最终精炼（±10%范围，高精度）
    # 使用原始分辨率，20个采样点，获得最精确的匹配结果
    full_img = img_pyramid[-1]  # 原始分辨率
    full_template = template_pyramid[-1]

    scale_range = (max_scale - min_scale) * 0.1
    final_min = max(min_scale, best_coarse_scale - scale_range)
    final_max = min(max_scale, best_coarse_scale + scale_range)
    final_scales = np.linspace(final_min, final_max, 20)

    best_scale = best_coarse_scale
    best_score = -1
    best_location = None

    for scale in final_scales:
        h, w = full_template.shape[:2]
        if h * scale < 2 or w * scale < 2:
            continue
        resized_template = cv2.resize(full_template,
                                     (int(w * scale), int(h * scale)))
        if resized_template.shape[0] > full_img.shape[0] or \
           resized_template.shape[1] > full_img.shape[1]:
            continue

        result = cv2.matchTemplate(full_img, resized_template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)

        if score > best_score:
            best_score = score
            best_scale = scale
            best_location = location

    return best_scale, best_score, best_location


def search_template(scale=(0.5, 2), search_num=200, use_pyramid=False):
    """搜索最优的模板缩放比例和位置

    Args:
        scale: (min_scale, max_scale) 缩放范围
        search_num: 线性搜索时的采样点数（仅当use_pyramid=False时使用）
        use_pyramid: 是否使用金字塔优化搜索
            - False（默认）：使用原有的两轮线性搜索算法，兼容旧代码
            - True：使用图像金字塔优化算法，速度快约6倍

    Returns:
        [ind, score, scale]: 最佳匹配的位置、分数和缩放比例
    """
    image, template = my_value.image, my_value.template
    min_scale, max_scale = scale
    max_scale = min(max_scale, image.shape[0] / template.shape[0], image.shape[1] / template.shape[1])

    if use_pyramid:
        # 使用金字塔优化搜索
        scale_infer, score, location = pyramid_template_matching(
            image, template, min_scale, max_scale, pyramid_levels=3
        )
        # 转换为与原函数相同的返回格式
        ind = (location[1], location[0])  # (y, x)
        return [ind, score, scale_infer]
    else:
        # 使用原有的线性搜索算法
        # 局部暴力搜索算法，寻找最优的scale
        tmp = []

        max_idx = 0

        for i in range(2):
            for scale_val in np.linspace(min_scale, max_scale, search_num):
                ind, score, scale_val = match_template_by_scale(scale_val)
                tmp.append([ind, score, scale_val])

            # 寻找最佳
            max_idx = 0
            max_score = 0
            for idx, (ind, score, scale_val) in enumerate(tmp):
                if score > max_score:
                    max_idx, max_score = idx, score

            min_scale, max_scale = tmp[max(0, max_idx - 1)][2], tmp[min(len(tmp) - 1, max_idx + 1)][2]

            search_num = 2 * int((max_scale - min_scale) * max(template.shape[1], template.shape[0])) + 1

        return tmp[max_idx]


def estimate_crop_parameters(original_file=None, template_file=None, ori_img=None, tem_img=None,
                             scale=(0.5, 2), search_num=200, use_pyramid=False):
    """推测攻击后的图片在原图片中的位置、大小

    Args:
        original_file: 原始图像文件路径
        template_file: 模板图像文件路径
        ori_img: 原始图像数组（与original_file二选一）
        tem_img: 模板图像数组（与template_file二选一）
        scale: (min_scale, max_scale) 缩放范围
        search_num: 线性搜索时的采样点数（仅当use_pyramid=False时使用）
        use_pyramid: 是否使用金字塔优化搜索
            - False（默认）：使用原有算法，向后兼容
            - True：使用金字塔优化，速度快约6倍

    Returns:
        (x1, y1, x2, y2): 匹配区域的边界框坐标
        ori_img.shape: 原始图像的形状
        score: 匹配分数
        scale_infer: 推断的缩放比例
    """
    if template_file:
        tem_img = cv2.imread(template_file, cv2.IMREAD_GRAYSCALE)  # template image
    if original_file:
        ori_img = cv2.imread(original_file, cv2.IMREAD_GRAYSCALE)  # image

    if scale[0] == scale[1] == 1:
        # 不缩放
        scale_infer = 1
        scores = cv2.matchTemplate(ori_img, tem_img, cv2.TM_CCOEFF_NORMED)
        ind = np.unravel_index(np.argmax(scores, axis=None), scores.shape)
        ind, score = ind, scores[ind]
    else:
        my_value.set_val(image=ori_img, template=tem_img)
        ind, score, scale_infer = search_template(scale=scale, search_num=search_num, use_pyramid=use_pyramid)
    w, h = int(tem_img.shape[1] * scale_infer), int(tem_img.shape[0] * scale_infer)
    x1, y1, x2, y2 = ind[1], ind[0], ind[1] + w, ind[0] + h
    return (x1, y1, x2, y2), ori_img.shape, score, scale_infer


def recover_crop(template_file=None, tem_img=None, output_file_name=None, loc=None, image_o_shape=None):
    if template_file:
        tem_img = cv2.imread(template_file)  # template image

    (x1, y1, x2, y2) = loc

    img_recovered = np.zeros((image_o_shape[0], image_o_shape[1], 3))

    img_recovered[y1:y2, x1:x2, :] = cv2.resize(tem_img, dsize=(x2 - x1, y2 - y1))

    if output_file_name:
        cv2.imwrite(output_file_name, img_recovered)
    return img_recovered
