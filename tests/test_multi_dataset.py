import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_container_multi_dataset import alpha_box, build, overlap_ok, read_boxes, yolo_line


def make_photo(path, colour, box):
    image = Image.new('RGB', (400, 300), (200, 190, 170))
    ImageDraw.Draw(image).rounded_rectangle(box, radius=15, fill=colour)
    image.save(path)


class MultiDatasetTest(unittest.TestCase):
    def test_yolo_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            label = Path(folder) / 'a.txt'
            label.write_text(yolo_line(1, [10, 20, 110, 220], 400, 300) + '\n')
            [(category, box)] = read_boxes(label, 400, 300)
        self.assertEqual(category, 1)
        np.testing.assert_allclose(box, [10, 20, 110, 220], atol=1e-4)

    def test_alpha_box_and_overlap_limit(self):
        alpha = np.zeros((50, 60), np.uint8)
        alpha[10:30, 5:25] = 255
        self.assertEqual(alpha_box(alpha), [5.0, 10.0, 25.0, 30.0])
        self.assertIsNone(alpha_box(np.zeros((5, 5), np.uint8)))
        self.assertTrue(overlap_ok([0, 0, 10, 10], [[9, 9, 20, 20]]))   # 1% covered
        self.assertFalse(overlap_ok([0, 0, 10, 10], [[5, 0, 15, 10]]))  # 50% covered
        # A small box mostly under a big one is rejected even if the big one is barely covered.
        self.assertFalse(overlap_ok([0, 0, 4, 4], [[0, 0, 100, 100]]))

    def test_build_keeps_splits_apart_and_labels_every_paste(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, frames, output = root / 'src', root / 'frames', root / 'out'
            for split, colours in (('train', [(20, 60, 200), (200, 30, 30), (30, 160, 60)]),
                                   ('val', [(90, 90, 10), (10, 90, 90)]),
                                   ('test', [(120, 20, 120), (240, 140, 0)])):
                (source / 'images' / split).mkdir(parents=True)
                (source / 'labels' / split).mkdir(parents=True)
                for index, colour in enumerate(colours):
                    name = f'{split.upper()}-{index}'
                    make_photo(source / 'images' / split / f'{name}.jpg', colour, (150, 60, 230, 260))
                    (source / 'labels' / split / f'{name}.txt').write_text(
                        yolo_line(index % 2, [150, 60, 230, 260], 400, 300) + '\n')
            for clip in ('train/clip1-person', 'train/clip3-room', 'train/clip4-dim-room',
                         'holdout/clip2-person', 'holdout/clip5-dim-room'):
                (frames / clip).mkdir(parents=True)
                Image.new('RGB', (640, 480), (80, 80, 80)).save(frames / clip / 'f0000.jpg')

            report = build(source, frames, output, {'train': 6, 'val': 3, 'test': 4}, seed=1)

            self.assertEqual(report['leak_checks'], 'passed')
            self.assertEqual(report['copied_source_images'], {'train': 3, 'val': 2})
            self.assertEqual(len(list((output / 'images' / 'test').iterdir())), 4)  # scenes only
            for split in ('train', 'val', 'test'):
                for row in map(json.loads, (output / f'scenes-{split}.jsonl').read_text().splitlines()):
                    labels = (output / 'labels' / split / row['image'].replace('.jpg', '.txt')).read_text()
                    self.assertEqual(len(labels.splitlines()), row['boxes'])
                    self.assertGreaterEqual(row['boxes'], 2)
                    items = [s for s in row['sources'][1:]]
                    self.assertTrue(all(s.startswith(split.upper()) for s in items), row)
                    for line in labels.splitlines():
                        values = list(map(float, line.split()[1:]))
                        self.assertTrue(all(0 <= v <= 1 for v in values), line)
            with self.assertRaises(FileExistsError):
                build(source, frames, output, {'train': 1, 'val': 1, 'test': 1}, seed=1)


if __name__ == '__main__':
    unittest.main()
