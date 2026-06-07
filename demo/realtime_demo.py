#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时盲水印演示系统
Real-time Blind Watermark Demonstration

交互控制:
- 'e': 嵌入水印 (Embed watermark)
- 'x': 提取水印 (Extract watermark)
- 'a': 切换攻击类型 (Switch attack type)
- 'q': 退出 (Quit)
"""

import cv2
import numpy as np
import time
from pathlib import Path
import sys

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from blind_watermark import WaterMark


class RealtimeWatermarkDemo:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.watermark_text = "DEMO2026"
        self.password = "realtime_key"

        # 状态变量
        self.watermarked_frame = None
        self.attacked_frame = None
        self.extracted_text = ""
        self.current_attack = 0
        self.fps = 0
        self.last_time = time.time()

        # 攻击类型列表
        self.attacks = [
            ("无攻击", self.no_attack),
            ("亮度+30", self.brightness_attack),
            ("高斯噪声", self.noise_attack),
            ("缩放80%", self.scale_attack),
            ("JPEG压缩", self.jpeg_attack),
            ("旋转5°", self.rotation_attack),
        ]

        # 设置摄像头分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("实时水印演示系统启动")
        print("控制: e=嵌入 x=提取 a=切换攻击 q=退出")

    def calculate_fps(self):
        """计算FPS"""
        current_time = time.time()
        self.fps = 1.0 / (current_time - self.last_time)
        self.last_time = current_time

    def embed_watermark(self, frame):
        """嵌入水印"""
        try:
            temp_img = "/tmp/temp_frame.png"
            temp_wm = "/tmp/temp_wm.png"

            cv2.imwrite(temp_img, frame)
            bwm = WaterMark(password_img=1, password_wm=1)
            bwm.read_img(temp_img)
            bwm.read_wm(self.watermark_text, mode='str')
            bwm.embed(temp_wm)

            result = cv2.imread(temp_wm)
            return result if result is not None else frame
        except Exception as e:
            print(f"嵌入错误: {e}")
            return frame

    def extract_watermark(self, frame):
        """提取水印"""
        try:
            temp_img = "/tmp/temp_extract.png"
            cv2.imwrite(temp_img, frame)

            bwm = WaterMark(password_img=1, password_wm=1)
            text = bwm.extract(temp_img, wm_shape=len(self.watermark_text), mode='str')
            return text
        except Exception as e:
            print(f"提取错误: {e}")
            return "提取失败"

    # 攻击方法
    def no_attack(self, img):
        return img.copy()

    def brightness_attack(self, img):
        return np.clip(img.astype(np.int16) + 30, 0, 255).astype(np.uint8)

    def noise_attack(self, img):
        noise = np.random.normal(0, 15, img.shape).astype(np.int16)
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def scale_attack(self, img):
        h, w = img.shape[:2]
        scaled = cv2.resize(img, (int(w*0.8), int(h*0.8)))
        return cv2.resize(scaled, (w, h))

    def jpeg_attack(self, img):
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 50]
        _, encimg = cv2.imencode('.jpg', img, encode_param)
        return cv2.imdecode(encimg, 1)

    def rotation_attack(self, img):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), 5, 1.0)
        return cv2.warpAffine(img, M, (w, h))

    def create_display(self, original, watermarked, attacked):
        """创建显示界面"""
        h, w = original.shape[:2]

        # 调整所有图像尺寸
        display_w, display_h = 320, 240

        img1 = cv2.resize(original, (display_w, display_h))
        img2 = cv2.resize(watermarked if watermarked is not None else original, (display_w, display_h))
        img3 = cv2.resize(attacked if attacked is not None else original, (display_w, display_h))

        # 添加标签
        cv2.putText(img1, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img2, "Watermarked", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img3, f"Attack: {self.attacks[self.current_attack][0]}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 拼接上下布局
        top_row = np.hstack([img1, img2])

        # 创建信息面板
        info_panel = np.zeros((display_h, display_w*2, 3), dtype=np.uint8)
        info_panel[:] = (40, 40, 40)

        # 显示攻击后图像
        info_panel[:, :display_w] = img3

        # 显示文本信息
        y_offset = 40
        cv2.putText(info_panel, f"FPS: {self.fps:.1f}", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        y_offset += 40
        cv2.putText(info_panel, f"Watermark: {self.watermark_text}", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        y_offset += 40
        cv2.putText(info_panel, f"Extracted: {self.extracted_text}", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if self.extracted_text == self.watermark_text else (0, 0, 255), 2)

        y_offset += 60
        cv2.putText(info_panel, "Controls:", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_offset += 25
        cv2.putText(info_panel, "E - Embed watermark", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_offset += 20
        cv2.putText(info_panel, "X - Extract watermark", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_offset += 20
        cv2.putText(info_panel, "A - Switch attack", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y_offset += 20
        cv2.putText(info_panel, "Q - Quit", (display_w + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # 合并所有部分
        display = np.vstack([top_row, info_panel])

        return display

    def run(self):
        """主循环"""
        cv2.namedWindow('Realtime Watermark Demo', cv2.WINDOW_NORMAL)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("无法读取摄像头")
                break

            self.calculate_fps()

            # 应用当前攻击
            if self.watermarked_frame is not None:
                attack_func = self.attacks[self.current_attack][1]
                self.attacked_frame = attack_func(self.watermarked_frame)

            # 创建显示
            display = self.create_display(frame, self.watermarked_frame, self.attacked_frame)
            cv2.imshow('Realtime Watermark Demo', display)

            # 处理按键
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('e'):
                print("正在嵌入水印...")
                self.watermarked_frame = self.embed_watermark(frame)
                self.attacked_frame = None
                self.extracted_text = ""
                print("水印嵌入完成")
            elif key == ord('x'):
                if self.attacked_frame is not None:
                    print("正在提取水印...")
                    self.extracted_text = self.extract_watermark(self.attacked_frame)
                    print(f"提取结果: {self.extracted_text}")
                elif self.watermarked_frame is not None:
                    print("正在提取水印...")
                    self.extracted_text = self.extract_watermark(self.watermarked_frame)
                    print(f"提取结果: {self.extracted_text}")
                else:
                    print("请先嵌入水印 (按 'e')")
            elif key == ord('a'):
                self.current_attack = (self.current_attack + 1) % len(self.attacks)
                print(f"切换攻击: {self.attacks[self.current_attack][0]}")

        self.cap.release()
        cv2.destroyAllWindows()


def main():
    demo = RealtimeWatermarkDemo()
    demo.run()


if __name__ == "__main__":
    main()
