"""Export the fitted Hurdle model as a single ONNX graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from onnx import ModelProto, TensorProto, checker, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from code_review_assistant.ml.classifier import predict_ai_probabilities
from code_review_assistant.ml.fractional_regressor import FractionalLogisticRegressor, _TINY
from code_review_assistant.ml.predictor import ModelArtifactError, load_predictor
from code_review_assistant.ml.schema import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, schema_hash

ROOT = Path(__file__).resolve().parents[1]
INPUT = "features"
OUTPUTS = ("ai_probability", "conditional_ai_ratio", "estimated_ai_ratio")


def _pipeline_parameters(pipeline, estimator_type):
    if not isinstance(pipeline, Pipeline) or len(pipeline.steps) != 3:
        raise ValueError(f"expected a three-stage {estimator_type.__name__} pipeline")
    imputer, scaler, estimator = (step for _, step in pipeline.steps)
    if (
        type(imputer) is not SimpleImputer
        or imputer.strategy != "median"
        or imputer.add_indicator
        or not np.isnan(imputer.missing_values)
        or type(scaler) is not StandardScaler
        or not scaler.with_mean
        or not scaler.with_std
        or type(estimator) is not estimator_type
    ):
        raise ValueError(f"unsupported preprocessing or estimator for {estimator_type.__name__}")
    if estimator_type is LogisticRegression and (
        not np.array_equal(estimator.classes_, [0, 1])
        or getattr(estimator, "multi_class", "auto") == "multinomial"
    ):
        raise ValueError("the classifier must be binary logistic regression for classes [0, 1]")

    width = len(FEATURE_NAMES)
    weights = np.asarray(estimator.coef_, dtype=np.float64).reshape(-1, 1)
    bias = np.asarray(estimator.intercept_, dtype=np.float64).reshape(-1)
    parameters = {
        "median": imputer.statistics_,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
        "weights": weights,
        "bias": bias,
    }
    shapes = ((width,), (width,), (width,), (width, 1), (1,))
    for (name, value), shape in zip(parameters.items(), shapes, strict=True):
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"invalid {estimator_type.__name__} parameter: {name}")
    if np.any(scaler.scale_ <= 0):
        raise ValueError("scaler must have strictly positive scales")
    return {name: np.asarray(value, dtype=np.float64) for name, value in parameters.items()}


def _build_model(classifier, regressor, model_version: str) -> ModelProto:
    nodes = [helper.make_node("IsNaN", [INPUT], ["missing"])]
    initializers = [
        numpy_helper.from_array(np.array(_TINY, dtype=np.float64), "ratio_min"),
        numpy_helper.from_array(np.array(1.0 - _TINY, dtype=np.float64), "ratio_max"),
    ]
    for prefix, pipeline, estimator_type, output in (
        ("classifier", classifier, LogisticRegression, OUTPUTS[0]),
        ("regressor", regressor, FractionalLogisticRegressor, "raw_ratio"),
    ):
        for name, value in _pipeline_parameters(pipeline, estimator_type).items():
            initializers.append(numpy_helper.from_array(value, f"{prefix}_{name}"))
        nodes.extend([
            helper.make_node("Where", ["missing", f"{prefix}_median", INPUT], [f"{prefix}_filled"]),
            helper.make_node("Sub", [f"{prefix}_filled", f"{prefix}_mean"], [f"{prefix}_centered"]),
            helper.make_node("Div", [f"{prefix}_centered", f"{prefix}_scale"], [f"{prefix}_scaled"]),
            helper.make_node("MatMul", [f"{prefix}_scaled", f"{prefix}_weights"], [f"{prefix}_linear"]),
            helper.make_node("Add", [f"{prefix}_linear", f"{prefix}_bias"], [f"{prefix}_logit"]),
            helper.make_node("Sigmoid", [f"{prefix}_logit"], [output]),
        ])

    nodes.extend([
        helper.make_node("Clip", ["raw_ratio", "ratio_min", "ratio_max"], [OUTPUTS[1]]),
        helper.make_node("Mul", [OUTPUTS[0], OUTPUTS[1]], [OUTPUTS[2]]),
    ])
    graph = helper.make_graph(
        nodes,
        "code_review_hurdle",
        [helper.make_tensor_value_info(INPUT, TensorProto.DOUBLE, ["batch", len(FEATURE_NAMES)])],
        [helper.make_tensor_value_info(name, TensorProto.DOUBLE, ["batch", 1]) for name in OUTPUTS],
        initializers,
    )
    model = helper.make_model(
        graph,
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="Code Review Assistant",
    )
    helper.set_model_props(model, {
        "model_version": model_version,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_schema_hash": schema_hash(),
        "feature_names": json.dumps(list(FEATURE_NAMES)),
    })
    return model


def _verify_predictions(model: ModelProto, classifier, regressor) -> None:
    scaler = classifier.steps[1][1]
    deltas = np.random.default_rng(42).normal(size=(32, len(FEATURE_NAMES)))
    sample = scaler.mean_ + deltas * scaler.scale_
    sample[0] = 0.0
    sample[1] = np.nan
    sample[2, ::2] = np.nan
    ai_probability = predict_ai_probabilities(classifier, sample)
    conditional_ai_ratio = regressor.predict(sample)
    expected = np.column_stack(
        (ai_probability, conditional_ai_ratio, ai_probability * conditional_ai_ratio)
    )
    actual = np.hstack(ReferenceEvaluator(model).run(list(OUTPUTS), {INPUT: sample}))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def export_onnx(model_dir: Path, output: Path) -> None:
    """Convert existing, trusted artefacts and verify the graph before writing."""
    if output.suffix != ".onnx":
        raise ValueError("output must use the .onnx extension")

    predictor = load_predictor(model_dir, version_policy="raise")
    model = predictor.load()
    metadata = predictor.metadata
    if metadata["classifier"]["calibration"] != "none":
        raise ValueError("ONNX export requires a classifier with calibration='none'")

    exported = _build_model(model.classifier, model.regressor, metadata["model_version"])
    checker.check_model(exported, full_check=True)
    _verify_predictions(exported, model.classifier, model.regressor)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(exported.SerializeToString())
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, help="Defaults to <models-dir>/hurdle.onnx")
    args = parser.parse_args()
    output = args.output if args.output is not None else args.models_dir / "hurdle.onnx"
    try:
        export_onnx(args.models_dir, output)
    except (ModelArtifactError, ValueError, OSError) as error:
        parser.exit(1, f"ONNX export failed: {error}\n")
    print(f"Exported {output}")


if __name__ == "__main__":
    main()
