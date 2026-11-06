from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_balanced_test_sets import pick_matching  # noqa: E402


def scene(name, items, bottles):
    return {"name": name, "items": items, "bottles": bottles}


POOL = [scene(f"s{i}", 2 + i % 3, (i * 7) % (3 + i % 3)) for i in range(60)]


class PickMatchingTest(unittest.TestCase):
    def test_picks_the_same_number_of_items_per_photo(self):
        wanted = Counter({2: 3, 3: 2, 4: 4})
        picked = pick_matching(POOL, wanted, bottles=10)
        self.assertEqual(Counter(s["items"] for s in picked), wanted)
        self.assertEqual(len({s["name"] for s in picked}), 9)

    def test_matches_the_bottle_total_when_the_pool_allows(self):
        wanted = Counter({2: 3, 3: 2, 4: 4})
        picked = pick_matching(POOL, wanted, bottles=10)
        self.assertEqual(sum(s["bottles"] for s in picked), 10)

    def test_same_seed_gives_the_same_pick(self):
        wanted = Counter({3: 4})
        self.assertEqual(pick_matching(POOL, wanted, bottles=5), pick_matching(POOL, wanted, bottles=5))

    def test_refuses_when_too_few_scenes_of_a_size(self):
        with self.assertRaisesRegex(ValueError, "9 items"):
            pick_matching(POOL, Counter({9: 1}), bottles=0)


if __name__ == "__main__":
    unittest.main()
