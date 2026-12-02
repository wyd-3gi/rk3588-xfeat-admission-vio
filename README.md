# RK3588 XFeat-Admission-VIO 优化版

此工程由 [KaiFeng-Frank/xfeat-admission-vio](https://github.com/KaiFeng-Frank/xfeat-admission-vio/tree/2b0254871b0f5908dbc5f96444bbc172996b8292) 移植优化。其 RGB-D 惯性估计器源于 [S-VIO](https://github.com/oranfire/SVIO)，特征网络源于 [XFeat / Accelerated Features](https://github.com/verlab/accelerated_features)。估计器遵循 GPL-3.0，XFeat 模型及权重遵循上游 Apache-2.0。详见 [来源和许可证](NOTICE.md)。

交付源码包含定频复测所用的在线路径。CPU K 关键点与三核 RKNN FP16 R 可靠度并行，R 使用兼容归一化及原生 FP16 输入。估计器保留点、深度、线、面约束，关闭调试输出，使用 Dogleg 滑窗和稀疏深度后备。固定节拍视觉位姿与滑窗位姿均可独立记录。

## 1. 编译估计器

使用 **aarch64 Ubuntu 20.04、ROS Noetic、GCC 9、Ceres 1.14、OpenCV 4.2**。可在 RK3588 系统中原生编译，也可在同版本的 aarch64 容器或 chroot 编译。回放需要宿主板的 NPU 设备、可用的 RKNN 驱动及能读取时钟的 `/sys`。

在已经配置 ROS Noetic 软件源的环境中安装依赖：

```bash
sudo apt-get install build-essential cmake curl util-linux python3-numpy \
  libceres-dev libopencv-dev libeigen3-dev libboost-filesystem-dev \
  libboost-program-options-dev libboost-system-dev libpcl-dev \
  ros-noetic-ros-base ros-noetic-cv-bridge ros-noetic-image-transport \
  ros-noetic-tf ros-noetic-pcl-conversions ros-noetic-pcl-ros \
  ros-noetic-message-filters ros-noetic-rosbag
```

Linux 构建和回放默认使用 `2.5.1/linux/aarch64/librknnrt.so`。编译需要匹配的 `rknn_api.h`，可执行下面的命令获取参考板测使用的头文件。 [Rockchip RKNN SDK v2.3.2](https://github.com/airockchip/rknn-toolkit2/blob/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)

```bash
mkdir -p vendor/rknn/include
curl -fsSL https://raw.githubusercontent.com/airockchip/rknn-toolkit2/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h \
  -o vendor/rknn/include/rknn_api.h
```

也可设置 `RKNN_ROOT` 指向包含以下结构的 SDK 目录，路径相对于该目录。

```text
include/rknn_api.h
lib/librknnrt.so
```

```bash
./scripts/build-rk3588.sh
```

可用 `BUILD_JOBS` 调整编译并行度。产物位于 `.catkin/devel/lib/svio/svio_syn_node`。如果给构建脚本指定了其他工作区，回放时把 `SVIO_WS` 指向该工作区。

## 2. 生成 RKNN 模型

仓库包含优化后的 FP16 输入合同对应的 ONNX 图和 CPU K 权重。在 **x86_64 Linux、Python 3.8** 上用 `2.5.1/` 里的 **匹配版 RKNN Toolkit2 2.5.1 wheel** 生成 RKNN，同版本号的通用 wheel 可能生成不同模型一定要这个whl包。

```bash
conda create -n rk2 python=3.8 pip
conda activate rk2
python -m pip install --force-reinstall 2.5.1/rknn_toolkit2-2.5.1-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
./scripts/build-model.sh
sha256sum models/online/reliability_gray_normalized_fp16_sigmoid3.rknn
```

将生成的模型放在板端同名路径，也可设置 `SVIO_ONLINE_MODEL`。再次转换时可给 `build-model.sh` 传入新的输出文件路径。下表记录参考板测使用的文件 SHA-256。用随附 wheel 重建的 RKNN 文件 SHA-256 与参考模型不同。在同一块 RK3588 上，使用新模型及随附 Runtime 2.5.1 时，35 帧的特征候选输出与参考模型逐字节一致。使用其他 Toolkit 或运行库时，请重新在板上回放计时。

| 板测文件 | SHA-256 |
|---|---|
| `reliability_gray_normalized.onnx` | `932d209a11aa943b864c011d8342f5b25faa4e4339fbe7f141c19082bb9c5d1a` |
| `keypoint_head_fp32.bin` | `f658bc4cf921bce864ec0cbd945d2774c046dac86880e3ab3def73173790f4a3` |
| 生成的 FP16 RKNN | `13d2cf17a51d2963605e51d7669008179e2f78a68f8a669582c957bca62e3874` |

## 3. 准备数据和定频

从 [VCU-RVI 官方页面](https://vcu-rvi-dataset.github.io/) 下载完整的 `light1`、`light6`、`motion2` ROS1 bag 和对应真值。原始包与复测包的 SHA-256 见 [参考板测数据](docs/reference-benchmark.json)。用 Python 3.10 环境按采集时间重排 bag，保留三个传感器话题的原始负载和消息头。每条序列都执行一次：

```bash
python3 -m pip install rosbags==0.10.10
python3 deploy/online/make_sensor_paced_replay.py data/light1.bag data/light1-paced.bag
```

将重排后的 bag 放在板端磁盘上。复测使用 `/cam0/color`、`/cam0/depth` 和 `/imu`，相机参数见 [复测配置](config/rk3588.yaml)。在板端设置参考频率：

```bash
sudo ./scripts/set-benchmark-clocks.sh
```

该脚本配置 A55 1.800 GHz、两组 A76 2.256 / 2.304 GHz、NPU 1.000 GHz、DDR 2.112 GHz，并关闭各核的 idle state 1。设置持续到重启或重新修改。频点或 sysfs 路径不同的板卡需要采用固件实际支持的配置，频率不同的结果单独记录。

## 4. 在板上回放和生成报告

```bash
mkdir -p runs
./scripts/benchmark.sh light1 data/light1-paced.bag runs/light1
./scripts/benchmark.sh light6 data/light6-paced.bag runs/light6
./scripts/benchmark.sh motion2 data/motion2-paced.bag runs/motion2
python3 scripts/report-benchmark.py runs/light1 light1 --ground-truth data/light1.gt.tum
```

`--ground-truth` 可省略。提供时使用空白分隔的 TUM 格式（秒、位置、四元数 xyzw）。每次回放使用新输出目录。脚本以 1× 播放，估计器绑 CPU 4–7，回放和 ROS 接收器绑 CPU 0–3，每两秒采样频率。端到端耗时从 RGB 回调计到本板 ROS 订阅端收到对应位姿。输出包含 `inputs.sha256`、`run_summary.txt`、`clocks.csv`、`stats.csv`、`xfeat_online.csv`、`receiver.csv` 和 `fixed_visual_audit.json`。

## 5. 参考结果

### 原工程对比

对照组使用上游公开的 RK3588S 在线 XFeat（`online_rt_*_v3`）板测。优化版使用本工程在 RK3588 上定频完成的三条 1× 回放。上游记录未给出相同的定频配置，表中按「原工程 → 优化版」列出两边各自的实测结果。 [上游测试说明](https://github.com/KaiFeng-Frank/xfeat-admission-vio/blob/main/experiments/13_online_admission_20261017/ONLINE_RECEIPT.md#5-rk3588s) · [上游逐序列计时](https://github.com/KaiFeng-Frank/xfeat-admission-vio/tree/main/experiments/13_online_admission_20261017/board_runs) · [优化版完整数据](docs/reference-benchmark.json)

| 序列 | 前端平均（ms） | 滑窗平均（ms） | 补点等待 P95（ms） | 滑窗 ATE（cm） |
|---|---:|---:|---:|---:|
| `light1` | 15.44 → **7.61** | 66.91 → **33.04** | 39.51 → **7.82** | 18.06 → **17.86** |
| `light6` | 23.42 → **10.82** | 56.95 → **22.55** | 39.50 → **8.85** | 28.13 → **25.64** |
| `motion2` | 19.49 → **8.43** | 67.52 → **28.88** | 42.33 → **9.32** | 14.50 → **13.93** |

与上游公开结果相比，前端平均耗时下降 **51–57%**，滑窗平均耗时下降 **51–60%**，补点等待 P95 下降 **78–80%**。上游公开数据没有同口径的端到端 P99，优化版的端到端数据见下表。

### 优化版完整序列

| 序列 | 完整 VIO P99 | 固定节拍位姿 P99 | 缺失时隙 |
|---|---:|---:|---:|
| `light1` | 83.79 ms | 40.85 ms | 0 / 1713 |
| `light6` | 79.66 ms | 45.87 ms | 12 / 1891 |
| `motion2` | 73.84 ms | 30.34 ms | 0 / 2163 |

完整滑窗视觉修正约为 10 Hz。固定节拍话题在相位校准后，以独立的新视觉观测填充 50 ms 时隙。IMU 预测单独发布。暗光 `light6` 的最长实收空窗约为 500 ms，严格连续 20 Hz 尚未达标。
