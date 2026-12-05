import unittest
from pathlib import Path

from examples.answer_earthbench_v2 import (
    _build_context,
    _parse_answer_choice,
    _safe_asset_path,
    _validate_task_id,
)


class EarthBenchV2HelpersTests(unittest.TestCase):
    def test_validate_task_id_bounds(self):
        self.assertEqual(_validate_task_id("101"), "101")
        for task_id in ("0", "249", "../1", "1.5"):
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                _validate_task_id(task_id)

    def test_asset_path_must_stay_inside_requested_task_folder(self):
        self.assertEqual(
            _safe_asset_path("data/question101/rain.tif", "101").as_posix(),
            "data/question101/rain.tif",
        )
        for path in (
            "../question101/rain.tif",
            "data/question102/rain.tif",
            "data/question101/../question102/rain.tif",
            r"data\question101\rain.tif",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                _safe_asset_path(path, "101")

    def test_agent_context_excludes_reference_annotation(self):
        task = {
            "question_id": "101",
            "modality": "Products",
            "question": "Compare the rainfall.",
            "choices": ["A", "B"],
            "reference_answer": "B",
        }
        context = _build_context(
            task,
            {"rain.tif": "/cache/rain.tif"},
            Path("/output"),
        )
        self.assertNotIn("reference_answer", context)
        self.assertEqual(context["choices"], {"A": "A", "B": "B"})

    def test_parse_answer_choice_uses_labeled_or_exact_answer(self):
        choices = ["1.87 mm", "2.46 mm", "3.05 mm", "3.64 mm"]
        self.assertEqual(_parse_answer_choice("B", choices), "B")
        self.assertEqual(_parse_answer_choice("Answer: C. 3.05 mm", choices), "C")
        self.assertEqual(_parse_answer_choice("2.46 mm", choices), "B")
        self.assertIsNone(_parse_answer_choice("The trend is increasing.", choices))


if __name__ == "__main__":
    unittest.main()
