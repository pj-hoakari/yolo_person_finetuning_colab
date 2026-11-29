"""評価セルの入力検証・クラス別集計・出力を、実推論なしで確認します。"""
import ast
import csv
from datetime import datetime, timezone
from html import escape
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml


class EvaluationCellTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        weights = self.run / "final/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"mock trained weights")
        self.images = self.root / "images/test"
        self.labels = self.root / "labels/test"
        self.images.mkdir(parents=True)
        self.labels.mkdir(parents=True)
        (self.images / "a.jpg").write_bytes(b"mock image")
        (self.labels / "a.txt").write_text("0 0.5 0.5 0.4 0.8\n1 0.5 0.2 0.1 0.1\n")
        self.data = self.root / "data.yaml"
        self.data.write_text(yaml.safe_dump({
            "path": str(self.root), "train": str(self.images), "val": str(self.images),
            "test": str(self.images), "names": {0: "person", 1: "head"},
        }))
        notebook = json.loads((Path(__file__).resolve().parents[1] / "yolo_person_finetuning.ipynb").read_text())
        source = "".join(next(c for c in notebook["cells"] if c.get("id") == "evaluation")["source"])
        definitions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
        self.ns = dict(
            Path=Path, datetime=datetime, timezone=timezone, escape=escape, csv=csv,
            hashlib=hashlib, json=json, math=math, tempfile=tempfile,
            IMG_FORMATS={"jpg", "png"},
            check_det_dataset=Mock(side_effect=lambda path, **kwargs: yaml.safe_load(Path(path).read_text())),
            img2label_paths=lambda paths: [p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt" for p in paths],
            ultralytics=SimpleNamespace(__version__="8.4.0"),
            torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
            display=Mock(), HTML=lambda value: value, Image=Mock(),
            smooth=Mock(side_effect=lambda values, fraction: SimpleNamespace(
                argmax=lambda: max(range(len(values)), key=values.__getitem__),
            )),
        )
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "evaluation", "exec"), self.ns)

    def inputs(self):
        return self.ns["evaluation_inputs"](**dict(
            run_dir=self.run, weights=None, data_yaml=self.data, split="test",
        ))

    def test_saved_and_explicit_weights(self):
        weights = self.inputs()
        self.assertEqual(weights, self.run / "final/weights/best.pt")
        self.ns["check_det_dataset"].assert_called_once_with(str(self.data), autodownload=False)
        local = self.run / "weights/best.pt"
        local.parent.mkdir()
        local.write_bytes(b"local best")
        self.assertEqual(self.inputs(), local)
        self.assertEqual(self.ns["evaluation_inputs"](self.run, weights, self.data, "val"), weights)

    def test_missing_weights_and_yaml_fail(self):
        with self.assertRaises(FileNotFoundError):
            self.ns["evaluation_inputs"](self.run, self.root / "missing.pt", self.data, "test")
        self.data.unlink()
        with self.assertRaises(FileNotFoundError):
            self.inputs()

    def test_train_and_missing_test_are_rejected(self):
        with self.assertRaises(ValueError):
            self.ns["evaluation_inputs"](self.run, None, self.data, "train")
        data = yaml.safe_load(self.data.read_text())
        del data["test"]
        self.data.write_text(yaml.safe_dump(data))
        with self.assertRaisesRegex(ValueError, "test"):
            self.inputs()

    def test_missing_labels_and_backgrounds(self):
        (self.images / "background.png").write_bytes(b"mock background")
        with self.assertRaisesRegex(FileNotFoundError, "background.txt"):
            self.inputs()
        (self.labels / "background.txt").write_text("")
        self.inputs()

    def test_invalid_labels(self):
        for label in ("2 .5 .5 .2 .2", "0 nan .5 .2 .2", "0 .5 .5 0 .2",
                      "0 .5 .5 2 .2", "0 .5 .5 .2", "0 x .5 .2 .2"):
            with self.subTest(label=label):
                (self.labels / "a.txt").write_text(label)
                with self.assertRaises(ValueError):
                    self.inputs()

    def test_wrong_class_mapping_is_rejected(self):
        data = yaml.safe_load(self.data.read_text())
        data["names"] = {0: "head", 1: "person"}
        self.data.write_text(yaml.safe_dump(data))
        with self.assertRaises(ValueError):
            self.inputs()

    def test_nonconsecutive_metric_indices_and_absent_class(self):
        metric = SimpleNamespace(box=SimpleNamespace(
            ap_class_index=[1], class_result=lambda index: (.8, .6, .7, .5),
        ))
        rows = self.ns["evaluation_rows"](metric, [0, 2])
        self.assertIsNone(rows[0]["AP50-95"])
        self.assertEqual(rows[1]["AP50-95"], .5)
        metric.box.ap_class_index = []
        self.assertEqual(self.ns["evaluation_rows"](metric, [1, 1])[0]["AP50"], 0)

    def test_invalid_metrics_stop_reporting(self):
        for value in (float("nan"), float("inf"), -1, 1.1):
            metric = SimpleNamespace(box=SimpleNamespace(
                ap_class_index=[0], class_result=lambda index: (value, .6, .7, .5),
            ))
            with self.assertRaises(FloatingPointError):
                self.ns["evaluation_rows"](metric, [1, 0])

    def mock_model(self, seen=1, counts=(1, 1)):
        result_dir = self.root / "evaluation/results"
        result_dir.mkdir(parents=True, exist_ok=True)
        for name in ("val_batch0_labels.jpg", "val_batch0_pred.jpg", "confusion_matrix.png", "BoxPR_curve.png"):
            (result_dir / name).touch()
        metrics = SimpleNamespace(
            box=SimpleNamespace(ap_class_index=[0, 1], class_result=lambda i: (.8, .6, .7, .5),
                                mean_results=lambda: [.8, .6, .7, .5],
                                f1_curve=[[.1, .9, .2], [.8, .4, .1]],
                                p_curve=[[.9, .75, .4], [.7, .5, .2]],
                                r_curve=[[.2, .85, .9], [.8, .9, 1.]]),
            nt_per_class=counts,
        )
        model = SimpleNamespace(names={0: "person", 1: "head"}, model=object(), callbacks={})
        self.ns["YOLO"] = Mock(return_value=model)
        self.ns["DetectionValidator"] = Mock(return_value=Mock(
            seen=seen, metrics=metrics, save_dir=result_dir,
        ))
        self.ns["CrowdHumanValidator"] = self.ns["DetectionValidator"]
        return model, result_dir

    def evaluate(self, baseline=False):
        with patch.object(tempfile, "mkdtemp", return_value=str(self.root / "evaluation")):
            return self.ns["evaluate_detection"](self.run, None, self.data, "test", 640, 8, baseline=baseline)

    def test_fp32_call_and_reports(self):
        model, result_dir = self.mock_model()
        _, saved_dir = self.evaluate()
        self.assertEqual(saved_dir, result_dir)
        args = self.ns["DetectionValidator"].call_args.kwargs["args"]
        self.assertEqual((args["split"], args["half"], args["compile"], args["max_det"]),
                         ("test", False, False, 1000))
        self.assertEqual(args["conf"], .001)
        summary = json.loads((result_dir / "evaluation_summary.json").read_text())
        self.assertEqual(summary["classes"][1]["AP50"], .7)
        self.assertEqual(summary["mean"]["mAP50-95"], .5)
        self.assertEqual(summary["weights_sha256"], hashlib.sha256(b"mock trained weights").hexdigest())
        with (result_dir / "evaluation_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertIn("80.0%", (result_dir / "evaluation_report.html").read_text())
        self.assertEqual(self.ns["Image"].call_count, 4)

    def test_report_uses_evaluated_counts(self):
        with (self.labels / "a.txt").open("a") as stream:
            stream.write("0 0.5 0.5 0.4 0.8\n")
        (self.images / "skipped.jpg").write_bytes(b"corrupt image")
        (self.labels / "skipped.txt").write_text("1 0.5 0.2 0.1 0.1\n")
        _, result_dir = self.mock_model(seen=1, counts=(1, 1))
        self.evaluate()
        summary = json.loads((result_dir / "evaluation_summary.json").read_text())
        self.assertEqual(summary["images"], 1)
        self.assertEqual([row["instances"] for row in summary["classes"]], [1, 1])

    def test_no_evaluated_labels_still_stops_reporting(self):
        self.mock_model(counts=(0, 0))
        with self.assertRaisesRegex(ValueError, "0件"):
            self.evaluate()

    def test_pretrained_coco_model_rejected_before_inference(self):
        model, _ = self.mock_model()
        model.names = {0: "person", 1: "bicycle"}
        with self.assertRaises(ValueError):
            self.evaluate()
        self.ns["DetectionValidator"].assert_not_called()

    def test_baseline_evaluates_person_without_treating_head_as_bicycle(self):
        model, result_dir = self.mock_model(counts=[1] + [0] * 79)
        model.names = {i: f'class_{i}' for i in range(80)}
        model.names.update({0: "person", 1: "bicycle"})
        validator = self.ns["DetectionValidator"].return_value
        validator.metrics.box.ap_class_index = [0]
        self.evaluate(baseline=True)
        args = self.ns["DetectionValidator"].call_args.kwargs["args"]
        self.assertEqual(args["classes"], [0])
        self.assertFalse(args["plots"])
        summary = json.loads((result_dir / "evaluation_summary.json").read_text())
        self.assertEqual(summary["evaluation_classes"], [0])
        self.assertEqual([row["class"] for row in summary["classes"]], ["person"])

    def test_person_comparison_uses_person_f1_threshold(self):
        self.mock_model()
        metrics = self.ns["DetectionValidator"].return_value.metrics
        row = self.ns["person_comparison_row"](metrics)
        self.assertEqual(row["precision"], .75)
        self.assertEqual(row["recall"], .85)
        self.assertEqual(row["AP50-95"], .5)
        self.ns["smooth"].assert_called_once_with(metrics.box.f1_curve[0], .1)
        metrics.nt_per_class = [0, 1]
        with self.assertRaisesRegex(ValueError, "人物の正解枠が0件"):
            self.ns["person_comparison_row"](metrics)

    def test_person_comparison_reports_zero_when_no_person_ap_is_available(self):
        self.mock_model()
        metrics = self.ns["CrowdHumanValidator"].return_value.metrics
        metrics.box.ap_class_index = [1]
        row = self.ns["person_comparison_row"](metrics)
        self.assertEqual([row[key] for key in ('precision', 'recall', 'AP50', 'AP50-95')], [0.] * 4)
        self.ns['smooth'].assert_not_called()

    def test_comparison_saves_values_and_differences(self):
        _, fine_dir = self.mock_model()
        fine, _ = self.evaluate()
        base_dir = self.root / "baseline"
        base_dir.mkdir()
        base = SimpleNamespace(nt_per_class=[1] + [0] * 79, box=SimpleNamespace(
            ap_class_index=[0], class_result=lambda i: (.5, .4, .45, .3),
            f1_curve=[[.1, .8, .2]], p_curve=[[.8, .55, .3]], r_curve=[[.1, .65, .9]],
        ))
        (base_dir / "evaluation_summary.json").write_text(json.dumps({"images": 1}))
        weights = self.root / "yolo26n.pt"
        weights.write_bytes(b"mock original weights")
        evaluate = Mock(return_value=(base, base_dir))
        with patch.dict(self.ns, evaluate_detection=evaluate):
            comparison = self.ns["compare_with_pretrained"](
                fine, fine_dir, self.run, weights, self.data, "test", 640, 8,
            )
        evaluate.assert_called_once_with(self.run, weights, self.data, "test", 640, 8, baseline=True)
        self.assertAlmostEqual(comparison["difference"]["AP50"], .25)
        self.assertAlmostEqual(comparison["difference"]["precision"], .2)
        with (fine_dir / "comparison_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["model"] for row in rows], ["元のyolo26n", "学習後"])
        self.assertIn("+25.0 pt", (fine_dir / "comparison_report.html").read_text())
        self.assertTrue((fine_dir / "comparison_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
