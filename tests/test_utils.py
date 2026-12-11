import unittest
from unittest.mock import Mock, patch

import torch
from munch import Munch

from pix2tex.utils import gpu_memory_check


class GPUMemoryCheckTest(unittest.TestCase):
    def test_uses_maximum_image_width_and_height(self):
        args = Munch(batchsize=2, channels=1, max_height=192, max_width=672,
                     min_height=32, num_tokens=16, max_seq_len=8, device='cpu', gpu_devices=[])
        model = Mock()
        model.data_parallel.side_effect = lambda *args, **kwargs: torch.ones((), requires_grad=True)

        with patch('torch.cuda.device'), patch('torch.cuda.empty_cache'):
            gpu_memory_check(model, args)

        self.assertEqual(model.data_parallel.call_count, 5)
        for call in model.data_parallel.call_args_list:
            self.assertEqual(call.args[0].shape, (2, 1, 192, 672))
