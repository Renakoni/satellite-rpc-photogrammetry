# 武汉大学遥感学院《卫星摄影测量》综合编程题目：地形无关控制方案建立 RPC 模型

_基于 ZY3 仿真影像、严格成像模型和地形无关虚拟控制点的 RPC 解算小项目。_

本仓库整理自武汉大学遥感学院《卫星摄影测量》综合编程题目。如果这份代码对后续同学有帮助，欢迎顺手点一个 star。

---

## 📋 这个项目做什么

项目使用老师提供的 ZY3 仿真影像、姿态、轨道、成像时间和相机指向角数据，建立严格成像模型；随后通过地形无关的虚拟控制点解算 RPC 参数，并使用 DEM 检查点进行精度评定。

---

## 📥 输入数据

项目的输入数据放在 `input_data/`。

```text
input_data/
├── ZY3_data/
│   ├── zy3.tif
│   ├── DX_ZY3_NAD_att.txt
│   ├── DX_ZY3_NAD_gps.txt
│   ├── DX_ZY3_NAD_imagingTime.txt
│   ├── NAD.cbr
│   └── NAD.txt
└── dem/
    └── output_hh.tif
```

### `input_data/ZY3_data`

这一部分是老师给的课程数据。

| 文件 | 作用 |
| --- | --- |
| `zy3.tif` | 仿真影像 |
| `DX_ZY3_NAD_att.txt` | 离散姿态数据，四元数形式，J2000 坐标系 |
| `DX_ZY3_NAD_gps.txt` | 离散轨道数据，WGS84/ECEF 坐标 |
| `DX_ZY3_NAD_imagingTime.txt` | 每一扫描行的成像时刻 |
| `NAD.cbr` | 相机指向角查找表 |
| `NAD.txt` | 相机安装/校准参数 |

该目录中的姿态、轨道、成像时间、相机指向角和影像数据可以用于建立严格成像模型，并生成影像覆盖区域的基础经纬度范围。该范围可作为下载 DEM 的空间参考。

### `input_data/dem/output_hh.tif`

这个 DEM 不是课程原始数据，而是根据影像覆盖范围另行准备的高程数据。

具体做法是：先利用 `ZY3_data` 中的轨道、姿态、成像时间、相机指向角和影像尺寸建立严格成像模型，生成一批虚拟地面点，并由这些点估计影像的大致经纬度范围；再按这个范围下载 Copernicus DEM。Copernicus DEM 是 ESA/Copernicus 提供的全球数字表面模型（DSM），可通过 Copernicus Browser/API 或 OpenTopography 获取 GLO-30 数据。[^1][^2]

本项目中，DEM 用于生成独立检查点并评定 RPC 模型精度；RPC 参数本身由严格成像模型生成的虚拟控制点解算。

---

## 🧭 算法流程

算法流程大致如下：

1. 读取影像、姿态、轨道、成像时间、相机指向角和 DEM
2. 把每一扫描行对应到正确的卫星位置和姿态
3. 计算 J2000 到 WGS84/ECEF 的旋转矩阵
4. 用严格成像模型生成虚拟控制点
5. 用虚拟控制点解算 RPC/RFM 参数
6. 用 DEM 检查点比较严格模型和 RPC 模型的像点差异

---

## 🗂️ 文件分工

| 文件 | 负责内容 |
| --- | --- |
| `main.py` | 程序入口，把整个流程串起来 |
| `PreProcessing.py` | 读取影像和 DEM，初始化参数，保存扫描行时间 |
| `calculate_rot.py` | 用 Astropy 计算 J2000/GCRS 到 WGS84/ITRS 的旋转矩阵 |
| `exterior_orientation_elements.py` | 读取姿态、轨道和成像时间，并做插值 |
| `CoordinateRotation.py` | 严格成像模型、视线向量、坐标转换、椭球求交 |
| `RPC.py` | RPC 参数解算、RPC 正算、训练点回代精度 |
| `accuracy_assessment.py` | DEM 检查点生成和精度评定 |

其中，核心的两块代码是：

- RPC 参数解算在 `RPC.py`
- 精度评定在 `accuracy_assessment.py`

---

## 🚀 运行方法

建议使用带 GDAL 的 conda 环境，例如：

```bash
conda create -n satellite-rpc python=3.12
conda activate satellite-rpc
conda install -c conda-forge gdal opencv scipy astropy numpy
```

需要的主要依赖：

| 依赖 | 用途 |
| --- | --- |
| `numpy` | 矩阵和数组计算 |
| `scipy` | 姿态和轨道插值 |
| `astropy` | J2000/GCRS 到 WGS84/ITRS 坐标转换 |
| `opencv-python` / `cv2` | 读取影像尺寸 |
| `gdal` / `osgeo` | 读取 DEM |

如果环境里缺 `scipy` 或 `astropy`，可以装到当前 conda 环境里：

```bash
python -m pip install scipy astropy
```

运行入口就是 `main.py`：

```bash
cd RPC-all
python main.py
```

程序会生成：

```text
intermediate_data/
result/
```

## ✅ 精度评定

程序会输出两类精度结果：训练点回代精度和 DEM 检查点精度。

### 训练点回代精度

文件：`result/training_accuracy.txt`

当前结果：

| 指标 | 数值 |
| --- | ---: |
| 训练点数量 | 726 |
| 行方向 RMSE | 0.0666 像素 |
| 列方向 RMSE | 0.1540 像素 |
| 总体 RMSE | 0.1678 像素 |
| 行方向最大误差 | 0.3345 像素 |
| 列方向最大误差 | 1.0493 像素 |

这个结果用于检查 RPC 是否正确拟合虚拟控制点。如果训练点误差较大，后续 DEM 检查点精度评定也就没有参考意义。

### DEM 检查点精度

文件：`result/accuracy_results.txt`

当前结果：

| 指标 | 数值 |
| --- | ---: |
| 检查点数量 | 441 |
| 行方向 RMSE | 0.5775 像素 |
| 列方向 RMSE | 0.2843 像素 |
| 总体 RMSE | 0.6437 像素 |
| 行方向 MAE | 0.4923 像素 |
| 列方向 MAE | 0.2413 像素 |
| 行方向最大误差 | 1.3696 像素 |
| 列方向最大误差 | 0.6217 像素 |

这一结果说明程序已使用 DEM 网格生成 441 个检查点，而不是使用少量默认点进行评价。

---

## 📤 输出文件

| 路径 | 内容 |
| --- | --- |
| `intermediate_data/ac_time.txt` | 每一扫描行对应的 UTC 时间 |
| `intermediate_data/rot.txt` | J2000/GCRS 到 WGS84/ITRS 的旋转矩阵 |
| `intermediate_data/gcp.npy` | 虚拟控制点 |
| `intermediate_data/range.npy` | 影像覆盖经纬度范围 |
| `intermediate_data/checkpt.npy` | DEM 检查点 |
| `result/rpc_results.txt` | RPC 参数文本结果 |
| `result/coeff.npy` | RPC 系数数组 |
| `result/params.npy` | RPC 归一化参数 |
| `result/training_accuracy.txt` | 训练点回代精度 |
| `result/accuracy_results.txt` | DEM 检查点精度评价 |
| `result/row_errors.npy` / `result/col_errors.npy` | 行列方向误差 |

---

## 🧪 使用提示

- `input_data/ZY3_data` 是课程提供的数据，建议保持原样。
- `input_data/dem/output_hh.tif` 是按影像覆盖范围下载的 DEM。更换影像或足迹范围后，需要重新准备对应 DEM。
- 如果 `accuracy_assessment.py` 报 DEM 范围错误，先检查 `range.npy` 与 DEM 是否覆盖同一区域。
- 课程报告可以直接引用 `training_accuracy.txt` 和 `accuracy_results.txt` 中的精度表。

---

## 📄 License

This project is released under the MIT License. See [`LICENSE`](./LICENSE).

---

## 🙋 说明

本项目是课程作业整理版，不是工业级 RPC 工具箱。代码保留了一些课程实现痕迹，比如文件名大小写不完全统一、部分注释比较随手。主流程已经跑通，精度结果可以支撑课程报告。

如果你也在做《卫星摄影测量》综合编程题目，希望这个仓库能帮你少绕一点路。觉得有用的话，可以点个 star。

[^1]: Copernicus Data Space Ecosystem. "Copernicus DEM - Global and European Digital Elevation Model." https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM

[^2]: OpenTopography. "Copernicus GLO-30 Digital Elevation Model." https://portal.opentopography.org/raster?opentopoID=OTSDEM.032021.4326.3
