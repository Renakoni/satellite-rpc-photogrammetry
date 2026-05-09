import numpy as np
from pathlib import Path
from multiprocessing import Pool  # 退回到使用普通的Pool
from functools import partial

import accuracy_assessment
import exterior_orientation_elements
import RPC
import CoordinateRotation
import multiprocessing
import PreProcessing
import calculate_rot

def calculate_ground_point(image_point, rotation, exterior_elements, height):
    """
    计算给定像点和高程值对应的地面点坐标

    参数:
        image_point: 像点坐标 [row, col]
        rotation: 旋转矩阵对象
        exterior_elements: 外方位元素对象
        height: 高程值

    返回:
        地面点的XYZ坐标
    """

    row, col = image_point  # 行, 列
    return rotation.get_XYZ(
        rotation.ux[:, col],
        rotation.R_b2j[row, :, :],
        rotation.R_j2w[row, :, :],
        exterior_elements.interpolated_positions[row, :],
        height
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()

    file_path = Path('input_data/ZY3_data')
    inter_path = Path('intermediate_data')
    out_path = Path('./result')

    # 确保输出目录存在
    inter_path.mkdir(exist_ok=True)
    out_path.mkdir(exist_ok=True)

    # 进行预处理
    preprocessing_result = PreProcessing.do_preprocess()

    # 配置计算参数
    config = preprocessing_result['config']
    grid_rows, grid_cols = config['ctrl_grid_m'], config['ctrl_grid_n']
    num_height_layers = config['ctrl_layers']
    min_height, max_height = config['min_height'], config['max_height']
    image_width, image_height = config['img_col'], config['img_row']
    max_iterations = config['iter_time']
    convergence_threshold = config['threshold']

    # 计算旋转矩阵
    rotation_file = calculate_rot.generate_rot()

    # ————摄影瞬间对应的外方位元素———————
    attitude_data_path = str(file_path / "DX_ZY3_NAD_att.txt")
    gps_data_path = str(file_path / "DX_ZY3_NAD_gps.txt")
    image_time_path = str(file_path / "DX_ZY3_NAD_imagingTime.txt")

    exterior_elements = exterior_orientation_elements.EOE(attitude_data_path, gps_data_path, image_time_path)

    # ————确定每个像点的旋转矩阵———————
    camera_direction_path = str(file_path / "NAD.cbr")
    camera_matrix_path = str(file_path / "NAD.txt")
    j2000_to_wgs84_path = str(inter_path / 'rot.txt')
    rotation = CoordinateRotation.Rotation(camera_matrix_path, camera_direction_path, j2000_to_wgs84_path, exterior_elements)

    """
    # 保存旋转矩阵
    np.save(str(inter_path / 'j2w.npy'), rot.R_j2w)
    np.save(str(inter_path / 'b2j.npy'), rot.R_b2j)
    np.save(str(inter_path / 'ux.npy'), rot.ux)
    """

    # 生成所有像方坐标点与高程层
    col_positions = np.linspace(0, image_width - 1, grid_cols + 1, dtype=np.int32)
    row_positions = np.linspace(0, image_height - 1, grid_rows + 1, dtype=np.int32)
    image_points = np.array([[row, col] for row in row_positions for col in col_positions])

    height_layers = np.linspace(min_height, max_height, num_height_layers)

    num_image_points = len(image_points)
    ground_points = np.zeros((num_height_layers * num_image_points, 3))

    # 获取CPU核心数，设置合理的进程数
    cpu_count = multiprocessing.cpu_count()
    process_count = min(6, cpu_count)  # 使用6个进程或CPU核心数


    # 对每个高程层计算地面点坐标
    for layer_idx, height in enumerate(height_layers):
        # 创建部分函数，固定rotation、exterior_elements和height参数
        process_func = partial(
            calculate_ground_point,
            rotation=rotation,
            exterior_elements=exterior_elements,
            height=height
        )

        # 并行计算当前层的所有点
        with Pool(process_count) as pool:
            results = pool.map(process_func, image_points)

        # 将结果填入预分配的数组
        start_idx = layer_idx * num_image_points
        end_idx = (layer_idx + 1) * num_image_points
        ground_points[start_idx:end_idx] = np.array(results).squeeze()

    # 将笛卡尔坐标转换为地理坐标
    ground_points = rotation.wgs84_to_gcs(ground_points)

    # 保存生成的地面控制点
    np.save(str(inter_path / "gcp.npy"), ground_points)
    print("虚拟控制点构建完成")

    # 重复像方坐标以匹配所有高程层的地面点
    image_points_repeated = np.tile(image_points, (num_height_layers, 1))

    # 计算RPC模型参数
    rpc_model = RPC.RPC()
    row_num_coefs, row_den_coefs, col_num_coefs, col_den_coefs, is_converged = rpc_model.solve(
        image_points_repeated, ground_points, max_iterations, convergence_threshold
    )

    print("RPC解算完成")

    # 如果解算成功，保存结果
    if is_converged:
        rpc_model.save_results(str(out_path))
        rpc_model.save_npy(str(out_path))

        training_accuracy = rpc_model.evaluate_fit(image_points_repeated, ground_points)
        with open(out_path / "training_accuracy.txt", "w", encoding="utf-8") as f:
            f.write("---------- RPC训练点回代精度 ----------\n")
            f.write(f"训练点数量: {training_accuracy['num_points']}\n")
            f.write(f"行方向 RMSE: {training_accuracy['row_rmse']:.4f} 像素\n")
            f.write(f"列方向 RMSE: {training_accuracy['col_rmse']:.4f} 像素\n")
            f.write(f"总体 RMSE: {training_accuracy['total_rmse']:.4f} 像素\n")
            f.write(f"行方向最大误差: {training_accuracy['row_max_error']:.4f} 像素\n")
            f.write(f"列方向最大误差: {training_accuracy['col_max_error']:.4f} 像素\n")

        # 计算并保存经纬度范围
        latitude_min, latitude_max = ground_points[:, 0].min(), ground_points[:, 0].max()
        longitude_min, longitude_max = ground_points[:, 1].min(), ground_points[:, 1].max()
        np.save(
            str(inter_path / 'range.npy'),
            np.array([longitude_max, longitude_min, latitude_max, latitude_min])
        )

        # ———— 精度评定 ————
        print("\n开始进行精度评定...")

        # 使用检查点网格进行精度评定
        check_grid_m = config['check_grid_m']
        check_grid_n = config['check_grid_n']

        # 获取DEM文件路径
        dem_path = Path('input_data/dem/output_hh.tif')

        # 生成检查点
        check_points = accuracy_assessment.get_check_grid(
            str(inter_path / 'range.npy'),
            str(dem_path),
            check_grid_m,
            check_grid_n
        )

        # 保存检查点
        np.save(str(inter_path / "checkpt.npy"), check_points)
        print(f"已生成 {len(check_points)} 个检查点")

        # 评估RPC模型精度
        accuracy_results = accuracy_assessment.assess_accuracy(
            rpc_model,
            check_points,
            rotation,
            exterior_elements,
            str(out_path)
        )

        print("精度评定完成")
    else:
        print("RPC解算未收敛，请调整参数后重试")
