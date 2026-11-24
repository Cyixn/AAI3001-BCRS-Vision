from pathlib import Path
import io
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_space import browser_jpeg, spread, summary  # noqa: E402


class SpreadTest(unittest.TestCase):
    def test_takes_evenly_spaced_paths_in_sorted_order(self):
        paths = [Path(f"{i:02d}.jpg") for i in range(10)]
        self.assertEqual(spread(list(reversed(paths)), 5), [paths[i] for i in (0, 2, 4, 6, 8)])

    def test_returns_everything_when_asked_for_more(self):
        paths = [Path("b.jpg"), Path("a.jpg")]
        self.assertEqual(spread(paths, 5), [Path("a.jpg"), Path("b.jpg")])


class BrowserJpegTest(unittest.TestCase):
    def test_shrinks_long_edge_but_never_upscales(self):
        from PIL import Image
        for size, edge, expected in (((4080, 3072), 2560, (2560, 1928)), ((800, 600), 1280, (800, 600))):
            with Image.open(io.BytesIO(browser_jpeg(Image.new("RGB", size), edge, 90))) as result:
                self.assertEqual(result.size, expected)


class SummaryTest(unittest.TestCase):
    def test_reports_median_p90_and_max(self):
        self.assertEqual(summary([float(i) for i in range(1, 11)]), {"n": 10, "median": 5.5, "p90": 9.0, "max": 10.0})


if __name__ == "__main__":
    unittest.main()
