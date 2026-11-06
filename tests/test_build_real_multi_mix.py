from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_real_multi_mix import build_real_mix  # noqa: E402


def make_set(root: Path, files: dict[str, list[str]]) -> None:
    """files maps split -> image stems; each gets a one-line label."""
    for split, stems in files.items():
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            (root / "images" / split / f"{stem}.jpg").write_bytes(b"jpg")
            (root / "labels" / split / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n")


def stems(root: Path, split: str) -> list[str]:
    return sorted(p.stem for p in (root / "images" / split).iterdir())


class BuildRealMixTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.base, self.real, self.out = self.tmp / "base", self.tmp / "real", self.tmp / "out"
        make_set(self.base, {"train": ["b1"], "val": ["v1"], "test": ["t1"]})
        make_set(self.real, {"train": ["S1-A-x", "S5-A-y"], "test": ["F1-1"]})

    def test_real_train_photos_are_repeated_and_held_out_layouts_go_to_val(self):
        build_real_mix(self.base, self.real, self.out, repeat=2, val_layouts=("S5",))
        self.assertEqual(stems(self.out, "train"), ["REALMULTI-r0-S1-A-x", "REALMULTI-r1-S1-A-x", "b1"])
        self.assertEqual(stems(self.out, "val"), ["REALMULTI-S5-A-y", "v1"])
        self.assertEqual((self.out / "labels/train/REALMULTI-r1-S1-A-x.txt").read_text(), "0 0.5 0.5 0.1 0.1\n")

    def test_real_test_photos_never_enter_the_mix(self):
        build_real_mix(self.base, self.real, self.out, repeat=2, val_layouts=("S5",))
        self.assertEqual(stems(self.out, "test"), ["t1"])
        self.assertNotIn("F1-1", " ".join(stems(self.out, "train") + stems(self.out, "val")))

    def test_writes_a_dataset_yaml_pointing_at_the_output(self):
        build_real_mix(self.base, self.real, self.out, repeat=1, val_layouts=())
        text = (self.out / "dataset.yaml").read_text()
        self.assertIn(f"path: {self.out.resolve().as_posix()}", text)
        self.assertIn("1: metal_can", text)

    def test_refuses_a_non_empty_output(self):
        (self.out).mkdir()
        (self.out / "x").write_text("")
        with self.assertRaises(FileExistsError):
            build_real_mix(self.base, self.real, self.out, repeat=1, val_layouts=())


if __name__ == "__main__":
    unittest.main()
