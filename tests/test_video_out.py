import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import video_out


class VideoHandlerInitTest(unittest.TestCase):
    def test_module_imports_and_handler_stores_image_format(self):
        handler = video_out.VideoHandler(
            carrier_path=Path("carrier.mp4"),
            temp_dir=Path("temp"),
            carrier_frame_length=0.04,
            carrier_framecount=10,
            output_framecount=12,
            image_format="png",
        )
        self.assertEqual(handler.image_format, "png")
        self.assertEqual(handler.framecount, 10)
        self.assertEqual(handler.output_frame_count, 12)
        self.assertEqual(handler.frames_dir, Path("temp") / "frames")


if __name__ == "__main__":
    unittest.main()
