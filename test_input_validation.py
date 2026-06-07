import unittest

import numpy as np

from blind_watermark.att import (
    combined_attack_chain,
    gaussian_blur_att,
    jpeg_compression_att,
    median_filter_att,
    sharpen_att,
)
from blind_watermark.bwm_core import WaterMarkCore


class WaterMarkCoreValidationTests(unittest.TestCase):
    def test_init_block_index_requires_image_initialization(self):
        core = WaterMarkCore(processes=1)

        with self.assertRaisesRegex(ValueError, "read_img"):
            core.init_block_index()


class AttackInputValidationTests(unittest.TestCase):
    def test_new_attacks_reject_missing_image(self):
        attacks = (
            jpeg_compression_att,
            gaussian_blur_att,
            median_filter_att,
            sharpen_att,
            combined_attack_chain,
        )

        for attack in attacks:
            with self.subTest(attack=attack.__name__):
                with self.assertRaisesRegex(ValueError, "input_img cannot be None"):
                    attack()

    def test_new_attacks_reject_unreadable_file(self):
        with self.assertRaisesRegex(ValueError, "input_img cannot be None"):
            jpeg_compression_att(input_filename="missing-image.png")

    def test_gaussian_blur_requires_positive_odd_kernel_size(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)

        for kernel_size in (0, 2, -1):
            with self.subTest(kernel_size=kernel_size):
                with self.assertRaisesRegex(ValueError, "positive odd"):
                    gaussian_blur_att(input_img=image, kernel_size=kernel_size)

    def test_median_filter_requires_positive_odd_kernel_size(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)

        for kernel_size in (0, 2, -1):
            with self.subTest(kernel_size=kernel_size):
                with self.assertRaisesRegex(ValueError, "positive odd"):
                    median_filter_att(input_img=image, kernel_size=kernel_size)


if __name__ == "__main__":
    unittest.main()
