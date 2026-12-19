import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import lipread as app


class Tests(unittest.TestCase):
    def test_ctc(self):
        vocab = ["<blank>", "▁HEL", "LO", "▁THERE", "<eos>"]
        self.assertEqual(app.decode([0, 1, 1, 2, 3, 4], vocab), "HELLO THERE")
        self.assertEqual(app.decode([1, 0, 1], vocab), "HEL HEL")
        self.assertEqual(app.decode([0, 4], vocab), "")

    def test_subtitles(self):
        self.assertEqual(app.stamp(25*3661 + 1), "01:01:01,040")

    def test_no_face(self):
        detector = SimpleNamespace(process=lambda _: SimpleNamespace(detections=[]))
        self.assertIsNone(app.crops([np.zeros((128,128,3), np.uint8)] * 20, detector))

    def test_multiple_faces(self):
        detector = SimpleNamespace(process=lambda _: SimpleNamespace(detections=[1, 2]))
        with self.assertRaisesRegex(ValueError, "Multiple"):
            app.crops([np.zeros((128,128,3), np.uint8)], detector)

    @patch("lipread.cv2.VideoCapture")
    def test_resampling(self, capture):
        for rate in (15, 25, 30, 60):
            video = capture.return_value
            video.get.return_value = rate
            video.read.side_effect = [(True, np.zeros((4, 4, 3)))] * rate + [(False, None)]
            self.assertEqual(len(list(app.frames("fixture"))), 25)
            self.assertTrue(video.release.called)


if __name__ == "__main__":
    unittest.main()
