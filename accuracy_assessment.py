import numpy as np
from osgeo import gdal
from pathlib import Path


def get_check_grid(path_range, path_dem, grid_m, grid_n):
    """
    生成均匀分布的检查点网格

    参数:
        path_range: 范围文件路径
        path_dem: DEM文件路径
        grid_m: 网格行数
        grid_n: 网格列数

    返回:
        检查点坐标数组 [B, L, H]
    """
    try:
        # 打开DEM文件
        dem_file = gdal.Open(path_dem)
        if dem_file is None:
            raise FileNotFoundError(f"无法打开DEM文件: {path_dem}")

        # 获取DEM数据
        im_width = dem_file.RasterXSize
        im_height = dem_file.RasterYSize
        im_data = dem_file.ReadAsArray(0, 0, im_width, im_height)
        transformer = dem_file.GetGeoTransform()

        # 载入范围数据
        range_data = np.load(path_range)
        if len(range_data) >= 4:
            lon_max, lon_min, lat_max, lat_min = range_data
        else:
            raise ValueError(f"范围数据格式不正确: {range_data}")

        print(f"范围数据: 经度: {lon_min}-{lon_max}, 纬度: {lat_min}-{lat_max}")

        # 缩小范围以避免边缘效应
        lat_max_adj = lat_max - 0.05
        lat_min_adj = lat_min + 0.05
        lon_max_adj = lon_max - 0.05
        lon_min_adj = lon_min + 0.05

        # 将地理坐标转换为像素坐标
        w_max, h_max = revert_transform(transformer, lon_max_adj, lat_min_adj)
        w_min, h_min = revert_transform(transformer, lon_min_adj, lat_max_adj)

        print(f"像素范围: w: {w_min}-{w_max}, h: {h_min}-{h_max}")

        # 均分格网点
        check_points = []
        for j in range(0, grid_n + 1):
            for i in range(0, grid_m + 1):
                h = int((h_max - h_min) / grid_n * j + h_min)
                w = int((w_max - w_min) / grid_m * i + w_min)

                # 确保在DEM范围内
                if 0 <= h < im_height and 0 <= w < im_width:
                    # 获取经纬度和高程
                    lon, lat = transform(transformer, w, h)
                    height = im_data[h, w]
                    check_points.append([lat, lon, height])

        if not check_points:
            raise ValueError("没有生成有效的检查点，请检查range.npy和DEM覆盖范围")

        return np.array(check_points)

    except Exception as e:
        raise RuntimeError(f"生成检查点网格时出错: {e}") from e


def transform(transformer, w, h):
    """
    将栅格坐标转换为地理坐标

    参数:
        transformer: 仿射变换参数
        w, h: 栅格坐标

    返回:
        x, y: 地理坐标
    """
    x = transformer[0] + w * transformer[1] + h * transformer[2]
    y = transformer[3] + w * transformer[4] + h * transformer[5]
    return x, y


def revert_transform(transformer, x, y):
    """
    将地理坐标转换为栅格坐标

    参数:
        transformer: 仿射变换参数
        x, y: 地理坐标

    返回:
        w, h: 栅格坐标
    """
    mat = np.array([[transformer[1], transformer[2]], [transformer[4], transformer[5]]])
    coe = np.array([x - transformer[0], y - transformer[3]])
    res = np.dot(np.linalg.inv(mat), coe)
    return res[0], res[1]  # w, h


def gcs_to_wgs84_safe(blh_array):
    """
    将大地坐标(纬度,经度,高程)转换为WGS84坐标系坐标(X,Y,Z)的安全版本
    可以处理一维和二维数组输入

    参数:
        blh_array: 大地坐标(纬度,经度,高程)
    返回:
        XYZ: WGS84坐标系坐标
    """
    # 确保输入是二维数组
    original_shape = blh_array.shape
    if len(original_shape) == 1:
        # 如果是一维数组，转为一行的二维数组
        blh_array = blh_array.reshape(1, -1)

    # 检查每行是否有3个元素
    if blh_array.shape[1] < 3:
        raise ValueError(f"输入数组每行应该有3个元素 (B,L,H)，但只有 {blh_array.shape[1]} 个元素")

    # WGS84椭球参数
    a = 6378137.0  # 长半轴
    b = 6356752.3141  # 短半轴
    e2 = 1 - (b / a) ** 2  # 第一偏心率平方
    pi = np.pi  # 使用NumPy的pi常量

    # 提取纬度、经度、高程
    B = blh_array[:, 0]  # 纬度
    L = blh_array[:, 1]  # 经度
    H = blh_array[:, 2]  # 高程

    # 将角度转换为弧度
    L_rad = L * pi / 180
    B_rad = B * pi / 180

    # 计算卯酉圈曲率半径
    N = a / np.sqrt(1 - e2 * np.sin(B_rad) ** 2)

    # 计算XYZ坐标
    X = (N + H) * np.cos(B_rad) * np.cos(L_rad)
    Y = (N + H) * np.cos(B_rad) * np.sin(L_rad)
    Z = (N * (1 - e2) + H) * np.sin(B_rad)

    # 组合结果
    XYZ = np.vstack((X, Y, Z)).T

    return XYZ


def wgs84_to_gcs_safe(XYZ):
    """
    将WGS84坐标系坐标(X,Y,Z)转换为大地坐标(纬度,经度,高程)的安全版本

    参数:
        XYZ: WGS84坐标系坐标
    返回:
        BLH: 大地坐标(纬度,经度,高程)
    """
    # 确保输入是二维数组
    original_shape = XYZ.shape
    if len(original_shape) == 1:
        # 如果是一维数组，转为一行的二维数组
        XYZ = XYZ.reshape(1, -1)

    # WGS84椭球参数
    a = 6378137.0  # 长半轴
    b = 6356752.314  # 短半轴
    e2 = (a ** 2 - b ** 2) / a ** 2  # 第一偏心率平方
    pi = np.pi  # 使用NumPy的pi常量

    # 初始化经纬度计算
    L = np.arctan2(XYZ[:, 1], XYZ[:, 0])  # 经度
    B = np.arctan(XYZ[:, 2] / np.sqrt(XYZ[:, 0] ** 2 + XYZ[:, 1] ** 2))  # 初始纬度估计

    # 迭代计算纬度和高程
    for i in range(100):
        N = a / np.sqrt(1 - e2 * np.sin(B) ** 2)  # 卯酉圈曲率半径
        H = np.sqrt(XYZ[:, 0] ** 2 + XYZ[:, 1] ** 2) / np.cos(B) - N  # 高程

        # 更新纬度值
        B_new = np.arctan((XYZ[:, 2] + N * e2 * np.sin(B)) / np.sqrt(XYZ[:, 0] ** 2 + XYZ[:, 1] ** 2))

        # 判断收敛条件
        if np.max(np.abs(B - B_new)) < 1e-7:
            break

        B = B_new

    # 将弧度转换为角度
    B_deg = B * 180 / pi
    L_deg = L * 180 / pi

    # 创建结果数组
    BLH = np.zeros((len(B), 3))
    BLH[:, 0] = B_deg  # 纬度
    BLH[:, 1] = L_deg  # 经度
    BLH[:, 2] = H  # 高程

    return BLH


def assess_accuracy(rpc_model, check_points, rotation, exterior_elements,
                    output_dir='./result', save_results=True):
    """
    评估RPC模型精度

    参数:
        rpc_model: RPC模型对象
        check_points: 检查点坐标数组 [B, L, H]
        rotation: 旋转矩阵对象
        exterior_elements: 外方位元素对象
        output_dir: 输出目录
        save_results: 是否保存结果

    返回:
        评估精度结果字典
    """
    try:
        # 确保检查点不为空
        if len(check_points) == 0:
            print("警告: 没有检查点可用于精度评估")
            return {"error": "没有检查点可用于精度评估"}

        # 确保检查点是二维数组
        if check_points.ndim == 1:
            print("警告: 检查点为一维数组，尝试重塑为二维数组")
            # 如果是一维数组，假设是单个点的[B,L,H]，转为二维数组
            check_points = check_points.reshape(1, -1)

        print(f"检查点形状: {check_points.shape}")

        # 将BLH坐标转换为XYZ坐标
        check_points_xyz = gcs_to_wgs84_safe(check_points)

        # 使用严格成像模型计算像方坐标
        pho_check, ground_check = calculate_image_points(
            check_points_xyz,
            exterior_elements.interpolated_positions,
            rotation.R_j2w,
            rotation.R_b2j,
            rotation.ux
        )

        # 检查是否有有效的像方点
        if len(pho_check) == 0:
            print("警告: 没有找到有效的像方点")
            return {"error": "没有找到有效的像方点"}

        # 将地面点转回大地坐标系
        ground_check_blh = wgs84_to_gcs_safe(ground_check)

        # 归一化坐标
        normalization_params = rpc_model.normalization_params
        image_points_norm, object_points_norm = rpc_model.normalize_coordinates(
            pho_check, ground_check_blh, normalization_params
        )

        # 使用RPC模型计算像方坐标
        pho_check_pred = rpc_model.calculate_image_coordinates(object_points_norm)

        # 反归一化像方坐标
        pho_check_pred_orig = rpc_model.denormalize_image_points(pho_check_pred, normalization_params)
        pho_check_orig = rpc_model.denormalize_image_points(image_points_norm, normalization_params)

        # 计算误差
        row_errors = pho_check_pred_orig[:, 0] - pho_check_orig[:, 0]
        col_errors = pho_check_pred_orig[:, 1] - pho_check_orig[:, 1]

        # 计算均方根误差(RMSE)
        row_rmse = np.sqrt(np.mean(row_errors ** 2))
        col_rmse = np.sqrt(np.mean(col_errors ** 2))
        total_rmse = np.sqrt(row_rmse ** 2 + col_rmse ** 2)

        # 计算平均绝对误差(MAE)
        row_mae = np.mean(np.abs(row_errors))
        col_mae = np.mean(np.abs(col_errors))

        # 计算最大误差
        row_max_error = np.max(np.abs(row_errors))
        col_max_error = np.max(np.abs(col_errors))

        # 打印精度评价结果
        print("---------- 精度评价结果 ----------")
        print(f"检查点数量: {len(pho_check_orig)}")
        print(f"行方向 RMSE: {row_rmse:.4f} 像素")
        print(f"列方向 RMSE: {col_rmse:.4f} 像素")
        print(f"总体 RMSE: {total_rmse:.4f} 像素")
        print(f"行方向 MAE: {row_mae:.4f} 像素")
        print(f"列方向 MAE: {col_mae:.4f} 像素")
        print(f"行方向最大误差: {row_max_error:.4f} 像素")
        print(f"列方向最大误差: {col_max_error:.4f} 像素")

        # 保存结果
        if save_results:
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)

            # 保存精度评价结果
            with open(output_path / "accuracy_results.txt", "w", encoding="utf-8") as f:
                f.write("---------- 精度评价结果 ----------\n")
                f.write(f"检查点数量: {len(pho_check_orig)}\n")
                f.write(f"行方向 RMSE: {row_rmse:.4f} 像素\n")
                f.write(f"列方向 RMSE: {col_rmse:.4f} 像素\n")
                f.write(f"总体 RMSE: {total_rmse:.4f} 像素\n")
                f.write(f"行方向 MAE: {row_mae:.4f} 像素\n")
                f.write(f"列方向 MAE: {col_mae:.4f} 像素\n")
                f.write(f"行方向最大误差: {row_max_error:.4f} 像素\n")
                f.write(f"列方向最大误差: {col_max_error:.4f} 像素\n")

            # 保存误差数据
            np.save(output_path / "row_errors.npy", row_errors)
            np.save(output_path / "col_errors.npy", col_errors)
            np.save(output_path / "check_points.npy", check_points)
            np.save(output_path / "pho_check_orig.npy", pho_check_orig)
            np.save(output_path / "pho_check_pred_orig.npy", pho_check_pred_orig)

        # 返回精度评价结果
        return {
            "num_points": len(pho_check_orig),
            "row_rmse": row_rmse,
            "col_rmse": col_rmse,
            "total_rmse": total_rmse,
            "row_mae": row_mae,
            "col_mae": col_mae,
            "row_max_error": row_max_error,
            "col_max_error": col_max_error,
            "row_errors": row_errors,
            "col_errors": col_errors,
            "check_points": check_points,
            "pho_check_orig": pho_check_orig,
            "pho_check_pred_orig": pho_check_pred_orig
        }
    except Exception as e:
        import traceback
        print(f"精度评估过程中出错: {e}")
        print(traceback.format_exc())
        return {"error": str(e)}


def calculate_image_points(object_points, gps_positions, R_j2w, R_b2j, ux):
    """
    使用二分法计算物方点对应的像方点坐标

    参数:
        object_points: 物方点坐标
        gps_positions: GPS位置数据
        R_j2w: J2000到WGS84坐标系转换矩阵
        R_b2j: 本体到J2000坐标系转换矩阵
        ux: 视向量

    返回:
        像方点坐标(行, 列)和有效的物方点
    """
    row_coords = []    # 存储行坐标
    col_coords = []    # 存储列坐标
    valid_ground_points = []    # 存储有效物方点

    total_points = gps_positions.shape[0]    # 位置数据数量

    # 遍历每个物方点
    for i in range(len(object_points)):
        ground_point = object_points[i, :]
        start_idx = 0
        end_idx = total_points - 1
        iteration_continues = True

        # 二分法搜索对应的像方点
        while iteration_continues and end_idx - start_idx > 1:
            mid_idx = int((start_idx + end_idx) / 2)

            # 计算三个位置的像方坐标
            x_start, y_start = calculate_image_point_collinearity(
                start_idx, R_j2w, R_b2j, ground_point, gps_positions)
            x_mid, y_mid = calculate_image_point_collinearity(
                mid_idx, R_j2w, R_b2j, ground_point, gps_positions)
            x_end, y_end = calculate_image_point_collinearity(
                end_idx, R_j2w, R_b2j, ground_point, gps_positions)

            # 判断点是否有效
            if (x_start < 0 and x_mid < 0 and x_end < 0) or (x_start > 0 and x_mid > 0 and x_end > 0):
                iteration_continues = False
            else:
                # 二分搜索
                if x_start * x_mid <= 0:
                    end_idx = mid_idx
                elif x_mid * x_end <= 0:
                    start_idx = mid_idx
                else:
                    start_idx = int((start_idx + mid_idx) / 2)
                    end_idx = int((end_idx + mid_idx) / 2)

                # 判断是否找到合适的位置
                if abs(end_idx - start_idx) <= 1:
                    row_coords.append(mid_idx)
                    # 找到最接近的y值对应的列索引
                    col_idx = np.argmin(np.abs(y_mid - ux[1, :]))
                    col_coords.append(col_idx)
                    valid_ground_points.append(ground_point)
                    break

    # 检查是否有有效点
    if not row_coords:
        return np.array([]), np.array([])

    # 返回结果，行列坐标和有效物方点
    return np.vstack((row_coords, col_coords)).T.astype(np.float64), np.array(valid_ground_points)


def calculate_image_point_collinearity(time_index, R_j2w, R_b2j, ground_point, gps_positions):
    """
    计算严密像点坐标（共线条件方程）

    参数:
        time_index: 时间索引
        R_j2w: J2000到WGS84坐标系转换矩阵
        R_b2j: 本体到J2000坐标系转换矩阵
        ground_point: 地面点坐标
        gps_positions: 卫星GPS位置

    返回:
        像方点坐标 (x, y)
    """
    satellite_position = gps_positions[time_index]  # 卫星位置

    # 计算旋转矩阵
    rotation_matrix = R_j2w[time_index] @ R_b2j[time_index]
    rotation_matrix_inv = np.linalg.inv(rotation_matrix)

    # 计算地面点在相机坐标系中的坐标
    camera_coords = rotation_matrix_inv @ (ground_point - satellite_position)

    # 计算像平面坐标
    # 处理camera_coords[2]接近0或为0的情况
    if abs(camera_coords[2]) < 1e-10:
        return float('inf'), float('inf')

    x = -camera_coords[0] / camera_coords[2]
    y = -camera_coords[1] / camera_coords[2]

    return x, y