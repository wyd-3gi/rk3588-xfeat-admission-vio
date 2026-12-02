#!/usr/bin/env python3
"""Convert reliability_gray.onnx (export_online_models.py) to an RK3588 RKNN model.

Use FP16 without quantization. The default toolkit version matches the published
model. The gray graph accepts an estimator uint8 frame after the runtime cast.
The gray_normalized graph takes a CPU-normalized float32 frame. The receipt
identifies the toolkit, compiler, and model files used for board verification.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import rknn as rknn_package
from rknn.api import RKNN


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", type=Path, required=True, help="reliability_gray.onnx")
    ap.add_argument("--out", type=Path, required=True, help="output .rknn")
    ap.add_argument("--input-name", choices=("gray", "gray_normalized"), default="gray",
                    help="graph input contract; gray_normalized expects CPU-normalized float32")
    ap.add_argument("--toolkit-version", default="2.3.2", help="expected version of the imported toolkit")
    ap.add_argument("--compiler-control-file", type=Path, help="optional Toolkit compiler settings JSON")
    a = ap.parse_args()
    toolkit_dir = Path(rknn_package.__file__).resolve().parent
    version_file = toolkit_dir / "VERSION"
    toolkit = version_file.read_text().strip() if version_file.is_file() else importlib.metadata.version("rknn-toolkit2")
    if toolkit != a.toolkit_version:
        raise RuntimeError(f"rknn-toolkit2 {toolkit} != {a.toolkit_version}")
    if a.out.exists():
        raise RuntimeError(f"refusing to overwrite {a.out}")
    onnx_path = a.onnx.resolve()
    config = {"mean_values": [[0]], "std_values": [[1]], "target_platform": "rk3588"}
    if a.compiler_control_file is not None:
        config["compiler_control_file"] = str(a.compiler_control_file.resolve(strict=True))
    rknn = RKNN(verbose=False)
    stages = {}
    try:
        for name, run in (
            ("config", lambda: rknn.config(**config)),
            ("load_onnx", lambda: rknn.load_onnx(model=str(onnx_path), inputs=[a.input_name],
                                                 input_size_list=[[1, 1, 480, 640]])),
            ("build", lambda: rknn.build(do_quantization=False)),
            ("export", lambda: rknn.export_rknn(str(a.out.resolve()))),
        ):
            stages[name] = run()
            if stages[name] != 0:
                raise RuntimeError(f"RKNN conversion failed: {stages}")
    finally:
        rknn.release()
    receipt = {"onnx": str(onnx_path), "onnx_sha256": sha256(onnx_path), "rknn": str(a.out),
               "rknn_sha256": sha256(a.out), "bytes": a.out.stat().st_size, "toolkit": toolkit,
               "target_platform": "rk3588", "input_name": a.input_name, "quantization": False, "stages": stages}
    for compiler in (toolkit_dir / "api" / "lib").glob("*/librknnc.so"):
        receipt.setdefault("bundled_compilers_sha256", {})[compiler.parent.name] = sha256(compiler)
    if a.compiler_control_file is not None:
        receipt["compiler_control_file"] = config["compiler_control_file"]
        receipt["compiler_control_sha256"] = sha256(a.compiler_control_file)
    if "RKNN_V2_AVGPOOL_HSPLIT_EXPERIMENT" in os.environ:
        receipt["avgpool_height_split"] = os.environ["RKNN_V2_AVGPOOL_HSPLIT_EXPERIMENT"]
    if "RKNN_V2_XFEAT_FP16_SIGMOID_MC" in os.environ:
        receipt["xfeat_fp16_sigmoid_mc"] = os.environ["RKNN_V2_XFEAT_FP16_SIGMOID_MC"]
    a.out.with_suffix(".json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(receipt, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
