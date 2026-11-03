import unittest

from analyzer import cli


class TestParseArgs(unittest.TestCase):
    def test_help(self):
        self.assertTrue(cli.parse_args(["--help"])["help"])
        self.assertTrue(cli.parse_args(["-h"])["help"])

    def test_predict(self):
        args = cli.parse_args(["--predict", "net.nn", "boards.txt"])
        self.assertEqual(args["mode"], "predict")
        self.assertEqual(args["loadfile"], "net.nn")
        self.assertEqual(args["chessfile"], "boards.txt")

    def test_train_saves_to_loadfile_by_default(self):
        args = cli.parse_args(["--train", "net.nn", "boards.txt"])
        self.assertEqual(args["mode"], "train")
        self.assertEqual(args["savefile"], "net.nn")

    def test_train_with_save(self):
        for argv in (
            ["--train", "--save", "out.nn", "net.nn", "boards.txt"],
            ["--save", "out.nn", "--train", "net.nn", "boards.txt"],
            ["--train", "net.nn", "boards.txt", "--save", "out.nn"],
        ):
            with self.subTest(argv=argv):
                self.assertEqual(cli.parse_args(argv)["savefile"], "out.nn")
                self.assertEqual(cli.parse_args(argv)["loadfile"], "net.nn")

    def test_errors(self):
        invalid = [
            [],
            ["net.nn", "boards.txt"],
            ["--predict", "--train", "net.nn", "boards.txt"],
            ["--predict", "--predict", "net.nn", "boards.txt"],
            ["--predict", "--save", "out.nn", "net.nn", "boards.txt"],
            ["--train", "net.nn", "boards.txt", "--save"],
            ["--train", "--save", "--predict", "net.nn", "boards.txt"],
            ["--train", "--save", "a.nn", "--save", "b.nn", "net.nn", "boards.txt"],
            ["--predict", "net.nn"],
            ["--predict", "net.nn", "boards.txt", "extra.txt"],
            ["--predict", "--verbose", "net.nn", "boards.txt"],
            ["--help", "--predict", "net.nn", "boards.txt"],
        ]
        for argv in invalid:
            with self.subTest(argv=argv), self.assertRaises(cli.UsageError):
                cli.parse_args(argv)


if __name__ == "__main__":
    unittest.main()
