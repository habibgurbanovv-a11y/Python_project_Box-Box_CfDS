
import tempfile
import unittest
from pathlib import Path

from boxbox.data_loader import load_data


class TestLoadData(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_valid_csv(self):
        path = self.directory / "sample.csv"
        path.write_text("drv,time\nVER,87.5\nHAM,88.1\n")

        df = load_data(path)

        self.assertEqual(df.shape, (2, 2))
        self.assertEqual(df.loc[0, "drv"], "VER")

    def test_load_valid_json(self):
        path = self.directory / "sample.json"
        path.write_text('[{"drv":"VER","time":87.5}]')

        df = load_data(path)

        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "drv"], "VER")

    def test_uppercase_extension(self):
        path = self.directory / "sample.CSV"
        path.write_text("drv,time\nVER,87.5\n")

        df = load_data(path)

        self.assertEqual(len(df), 1)

    def test_missing_file(self):
        path = self.directory / "missing.csv"

        with self.assertRaises(FileNotFoundError):
            load_data(path)

    def test_unsupported_extension(self):
        path = self.directory / "sample.txt"
        path.write_text("test")

        with self.assertRaises(ValueError):
            load_data(path)

    def test_directory_instead_of_file(self):
        with self.assertRaises(IsADirectoryError):
            load_data(self.directory)

    def test_empty_csv(self):
        path = self.directory / "empty.csv"
        path.write_text("")

        with self.assertRaises(ValueError):
            load_data(path)

    def test_csv_without_records(self):
        path = self.directory / "headers.csv"
        path.write_text("drv,time\n")

        with self.assertRaises(ValueError):
            load_data(path)

    def test_malformed_json(self):
        path = self.directory / "broken.json"
        path.write_text('{"drv": "VER"')

        with self.assertRaises(ValueError):
            load_data(path)


if __name__ == "__main__":
    unittest.main()
