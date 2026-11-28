"""Standard-library regression tests for the 12-slot training export."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from label_store import (POSE12_FLIP_IDX, TRAINING_CLASS_MAP, export_training_row,
                         training_data_yaml)

LABELS = Path("/Volumes/Josh_T7/Datalist/dataset1116_finish/pose_dataset/labels")


def actual_rows():
    found = {}
    if not LABELS.is_dir():
        return found
    for path in LABELS.glob("*/*.txt"):
        if path.name.startswith("._"):
            continue
        for line in path.read_text(encoding="ascii").splitlines():
            if line and not line.startswith("# ") and line.split()[0] in {"0", "1", "4", "5"}:
                found.setdefault(int(line.split()[0]), line)
        if len(found) == 4:
            return found
    return found


class TrainingExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = actual_rows()
        if not cls.rows:
            raise unittest.SkipTest("read-only dataset labels are unavailable")

    def test_class_mapping_and_slot_count_on_actual_labels(self):
        for internal, expected in TRAINING_CLASS_MAP.items():
            with self.subTest(internal=internal):
                self.assertIn(internal, self.rows)
                fields = export_training_row(self.rows[internal]).split()
                self.assertEqual(int(fields[0]), expected)
                self.assertEqual(len(fields), 41)  # class + box + 12 x/y/v

    def test_car_slots_drop_midpoints_and_person_drops_head(self):
        car = self.rows[0].split()
        person = self.rows[1].split()
        car12 = export_training_row(self.rows[0]).split()
        person12 = export_training_row(self.rows[1]).split()
        self.assertEqual(car12[5:], car[5:41])       # source slots 0..11 only
        self.assertEqual(person12[5:], person[20:56]) # source COCO slots 5..16
        self.assertEqual(len(car12[5:]), 36)          # source midpoints 12/13 absent

    def test_motorcycle_is_box_only(self):
        fields = export_training_row(self.rows[5]).split()
        self.assertEqual(fields[5:], ["0", "0", "0"] * 12)

    def test_off_image_point_is_clamped_and_ignored(self):
        row = self.rows[0].split()
        row[5], row[6], row[7] = "-0.25", "1.25", "2"
        fields = export_training_row(" ".join(row)).split()
        self.assertEqual(fields[5:8], ["0.0000000", "1.0000000", "0"])

    def test_horizontal_flip_pairs_preserve_left_right_semantics(self):
        # A horizontal flip maps x -> 1-x, then swaps each semantic pair.
        pts = [[0.05 * i, 0.2, 2] for i in range(12)]
        flipped = [[1 - p[0], p[1], p[2]] for p in pts]
        restored = [flipped[i] for i in POSE12_FLIP_IDX]
        for i, mate in enumerate(POSE12_FLIP_IDX):
            self.assertEqual(restored[i][0], 1 - pts[mate][0])
            self.assertEqual(POSE12_FLIP_IDX[mate], i)

    def test_data_yaml_contract(self):
        data = training_data_yaml(".")
        self.assertIn("names: {0: car, 1: truck, 2: person, 3: motorcycle}", data)
        self.assertIn("kpt_shape: [12, 3]", data)
        self.assertIn("flip_idx: [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]", data)
        self.assertIn("kpt_oks_sigmas: [0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089]", data)


if __name__ == "__main__":
    unittest.main()
