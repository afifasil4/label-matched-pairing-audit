"""Test of scripts/correct_cbis_labels.py with made-up records. It needs no data of the study.

Run from code/breast_fusion/:  python -m unittest tests.test_correct_cbis_labels
Expected result: "Ran 5 tests" and "OK". Passing it shows only that the tool follows its rule on these few made-up rows.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from correct_cbis_labels import run  # noqa: E402

HEAD_CSV = "patient_id,left or right breast,image view,abnormality id,pathology\n"
HEAD = "patient_id,lesion_type,side,view,abnormality_num,pathology,label,final_split,output_path,mammo_folder_name,mask_folder_name\r\n"
# Patient X1: two abnormalities on one side with different pathology. Patient X2: a mass and a calcification on one side.
RECORDS = {"mass_case_description_train_set.csv": "X1,LEFT,CC,1,BENIGN\nX1,LEFT,CC,2,MALIGNANT\n",
           "mass_case_description_test_set.csv": "X2,RIGHT,MLO,1,MALIGNANT\n",
           "calc_case_description_train_set.csv": "X3,LEFT,CC,1,BENIGN_WITHOUT_CALLBACK\n",
           "calc_case_description_test_set.csv": "X2,RIGHT,MLO,1,BENIGN\n"}


def row(patient, kind, side, view, number, pathology, label, split):
    folder = f"{kind}_{patient}_{side}_{view}"
    return f"{patient},{kind},{side},{view},{number},{pathology},{label},{split},data\\old\\{folder}.png,{folder},{folder}_{number}\r\n"


class TestCorrectLabels(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        for name in ("csv", "splits"):
            (self.root / name).mkdir()
        for name, text in RECORDS.items():
            (self.root / "csv" / name).write_bytes((HEAD_CSV + text).encode())
        self.write("cbis_masses_splits.csv", row("X1", "mass", "LEFT", "CC", 1, "BENIGN", 0, "train"),
                   row("X1", "mass", "LEFT", "CC", 2, "BENIGN", 0, "val"),        # wrong: the record of abnormality 1
                   row("X2", "mass", "RIGHT", "MLO", 1, "MALIGNANT", 1, "test"))
        self.write("cbis_calcs_splits.csv", row("X3", "calc", "LEFT", "CC", 1, "BENIGN", 0, "train"),
                   row("X2", "calc", "RIGHT", "MLO", 1, "MALIGNANT", 1, "test"))  # wrong: the record of the mass

    def tearDown(self):
        self.folder.cleanup()

    def write(self, name, *rows):
        (self.root / "splits" / name).write_bytes((HEAD + "".join(rows)).encode())

    def go(self):
        return run(self.root / "csv", self.root / "splits", self.root / "out")

    def test_the_two_wrong_labels_change(self):
        counts = self.go()
        self.assertEqual({k: n for k, n in counts.items() if n}, {("mass", "val"): 1, ("calc", "test"): 1})

    def test_nothing_else_changes(self):
        self.go()
        want = HEAD + row("X1", "mass", "LEFT", "CC", 1, "BENIGN", 0, "train") \
            + row("X1", "mass", "LEFT", "CC", 2, "MALIGNANT", 1, "val") + row("X2", "mass", "RIGHT", "MLO", 1, "MALIGNANT", 1, "test")
        self.assertEqual((self.root / "out" / "cbis_masses_splits.csv").read_bytes(), want.encode())
        want = HEAD + row("X3", "calc", "LEFT", "CC", 1, "BENIGN", 0, "train") + row("X2", "calc", "RIGHT", "MLO", 1, "BENIGN", 0, "test")
        self.assertEqual((self.root / "out" / "cbis_calcs_splits.csv").read_bytes(), want.encode())

    def test_an_image_without_a_record_stops_the_tool(self):
        self.write("cbis_calcs_splits.csv", row("X9", "calc", "LEFT", "CC", 1, "BENIGN", 0, "train"))
        with self.assertRaises(SystemExit):
            self.go()
        self.assertFalse((self.root / "out").exists())

    def test_an_unknown_split_stops_the_tool(self):
        for split in ("Test", "test ", "training", "validation", ""):  # each row has a record of its own in the training file
            with self.subTest(split=split):
                self.write("cbis_calcs_splits.csv", row("X3", "calc", "LEFT", "CC", 1, "BENIGN", 0, split))
                with self.assertRaisesRegex(SystemExit, "final_split"):
                    self.go()
                self.assertFalse((self.root / "out").exists())

    def test_an_existing_output_folder_is_refused(self):
        (self.root / "out").mkdir()
        with self.assertRaises(FileExistsError):
            self.go()


if __name__ == "__main__":
    unittest.main()
