from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np

from bcrs_vision.closeup_data import parse_training_clip_name, simulate_closeup, webcam_records


def write_clip(path, seconds=2, fps=10, size=(320, 180)):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(seconds * fps):
        writer.write(np.full((size[1], size[0], 3), (i * 7) % 255, np.uint8))
    writer.release()


class WebcamRecordsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.clips = self.data / "webcam-train"

    def tearDown(self):
        self.tmp.cleanup()

    def test_parse_training_clip_name(self):
        self.assertEqual(parse_training_clip_name(Path("metal_can__coke_zero__1.mp4")), ("metal_can", "coke_zero"))
        self.assertEqual(parse_training_clip_name(Path("other__face__2.mp4")), ("other", "face"))
        for bad in ("metal_can__coke.mp4", "can__coke__1.mp4", "metal_can____1.mp4"):
            with self.assertRaises(ValueError):
                parse_training_clip_name(Path(bad))

    def test_frames_are_sampled_labelled_and_grouped_by_product(self):
        write_clip(self.clips / "metal_can__coke_zero__1.avi")
        write_clip(self.clips / "metal_can__coke_zero__2.avi")
        write_clip(self.clips / "other__face__1.avi")
        records = webcam_records(self.clips, self.data, rate=4)
        cans = [r for r in records if r.label == "metal_can"]
        self.assertTrue(14 <= len(cans) <= 18)  # 2 clips x 2 s x 4 per second
        self.assertEqual({r.group for r in cans}, {"webcam:coke_zero"})
        self.assertEqual({(r.source, r.split) for r in records}, {("webcam", "trainval")})
        self.assertTrue(all((self.data / r.image_path).exists() for r in records))
        # Training input is the scanner's 0.70 centre square of a 320x180 frame.
        for value, want in zip(cans[0].bbox_xyxy, (97.0, 27.0, 223.0, 153.0)):
            self.assertAlmostEqual(value, want)

    def test_check_clips_are_never_used(self):
        write_clip(self.data / "check" / "metal_can__coke__1.avi")
        with self.assertRaisesRegex(ValueError, "check clips"):
            webcam_records(self.data / "check", self.data, rate=4)

    def test_min_fraction_keeps_most_of_the_frame(self):
        from PIL import Image
        image = Image.new("RGB", (200, 200), (255, 0, 0))
        image.paste((0, 0, 255), (0, 0, 100, 200))  # left half blue
        blue = []
        for seed in range(30):
            out = np.asarray(simulate_closeup(image, (0, 0, 200, 200), random.Random(seed), colour=False,
                                              min_fraction=0.9, rotate=False))
            blue.append(out[..., 2].mean() / 255)
        self.assertTrue(all(0.3 < b < 0.7 for b in blue), blue)


if __name__ == "__main__":
    unittest.main()
