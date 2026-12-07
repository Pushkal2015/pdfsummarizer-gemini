import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class AppSmokeTests(unittest.TestCase):
    def test_app_renders_before_upload(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=60)
        app.run()

        self.assertEqual(list(app.exception), [])
        self.assertEqual(app.title[0].value, "📄 Gemini PDF Summarizer")
        self.assertEqual(len(app.file_uploader), 1)
        self.assertTrue(app.info)
        self.assertTrue(any("Style" in select.label for select in app.selectbox))
        self.assertTrue(any("Output language" in select.label for select in app.selectbox))


if __name__ == "__main__":
    unittest.main()
