# Provenance and licensing

The estimator is distributed under GPL-3.0. See [LICENSE](LICENSE).

- [XFeat-Admission-VIO](https://github.com/KaiFeng-Frank/xfeat-admission-vio/tree/2b0254871b0f5908dbc5f96444bbc172996b8292) is the base of this optimized source tree. Its original notices and source-level copyright headers remain applicable.
- [S-VIO](https://github.com/oranfire/SVIO/tree/18cdfbcffecedaef593089e66db529becb750327), by Pengfei Gu and Ziyang Meng, supplies the RGB-D/inertial estimator and its camera-model code.
- The XFeat architecture and learned weights derive from [Accelerated Features](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a), by Guilherme Potje et al. The bundled ONNX and keypoint head inherit the [XFeat Apache-2.0 license](models/XFEAT_UPSTREAM_LICENSE_Apache-2.0.txt).
- RKNN Toolkit2, its runtime and SDK headers are governed by the vendor's terms. VCU-RVI replay data is obtained from the dataset authors.
