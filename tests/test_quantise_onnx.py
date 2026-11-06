import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantise_onnx import float_nodes  # noqa: E402


class FloatNodesTest(unittest.TestCase):
    def test_keeps_detect_decode_and_last_branch_convs_in_float(self):
        names = [
            "/model.0/conv/Conv",                          # backbone
            "/model.22/m.0/Mul",                           # neck
            "/model.23/cv2.0/cv2.0.0/conv/Conv",           # head branch, early conv
            "/model.23/cv3.1/cv3.1.1/cv3.1.1.0/act/Mul",   # head branch activation
            "/model.23/cv2.0/cv2.0.2/Conv",                # box distances
            "/model.23/cv3.2/cv3.2.2/Conv",                # class logits
            "/model.23/Concat_17", "/model.23/Sigmoid",    # decode
        ]
        self.assertEqual(float_nodes(names), [
            "/model.23/cv2.0/cv2.0.2/Conv", "/model.23/cv3.2/cv3.2.2/Conv",
            "/model.23/Concat_17", "/model.23/Sigmoid",
        ])


if __name__ == "__main__":
    unittest.main()
