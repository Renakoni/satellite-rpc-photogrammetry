#步骤：① J2000 坐标系转换地心地固坐标系；
#     ②建立姿态、轨道内插模型；
#     ③ 严格成像模型构建（正反投影变换）；
#     ④ 物方控制格网构建；
#     ⑤ RPC 模型参数解算、精度评定。
#①②③④⑤
#数据源:①DX_ZY3_NAD_att.txt - 卫星姿态数据文件，记录卫星在J2000惯性坐标系下的姿态信息
#      ②DX_ZY3_NAD_gps.txt - 卫星轨道数据文件，记录卫星在WGS84坐标系下的位置和速度信息
#      ③DX_ZY3_NAD_imagingTime.txt - 成像时间文件，记录每个扫描行的具体成像时刻
#      ④NAD.cbr - 相机指向角查找表(Camera Bore-sight Reference)，记录了相机的指向信息
#      ⑤NAD.txt - 相机校准参数文件，包含相机到本体坐标系的旋转矩阵参数，通常包括pitch、roll和yaw

#本函数作用：
#         ①设定RPC模型构建的参数
#         ②处理原始数据，为后续的坐标转换和模型构建做准备
#         ③通过读取实际DEM数据获取合理的高程范围，使"地形无关"方法更符合实际地形特征
#         ④准备坐标转换所需的精确时间信息，这是J2000到WGS84坐标转换的基础
#         ⑤生成后续处理所需的中间数据文件
import numpy as np
from osgeo import gdal
import cv2
import os
import exterior_orientation_elements


def transform(w, h, transformer):
    """使用仿射变换将栅格坐标转换为地理坐标"""
    x = transformer[0] + w * transformer[1] + h * transformer[2]
    y = transformer[3] + w * transformer[4] + h * transformer[5]
    return x, y


def create_revert_transform(transformer):
    """创建逆变换函数"""
    mat = np.array([[transformer[1], transformer[2]], [transformer[4], transformer[5]]])
    inv_mat = np.linalg.inv(mat)
    origin = np.array([transformer[0], transformer[3]])

    def revert_transform(x, y):
        """将地理坐标转换为栅格坐标"""
        coe = np.array([x - origin[0], y - origin[1]])
        res = np.dot(inv_mat, coe)
        return res[0], res[1]  # w,h

    return revert_transform


def convert_delta_to_hms(delta_day):
    """将小数天转换为时分秒"""
    day_hours = delta_day * 24
    hours = day_hours.astype(int)

    day_minutes = (day_hours - hours) * 60
    minutes = day_minutes.astype(int)

    seconds = ((day_minutes - minutes) * 60)

    return hours, minutes, seconds


def save_time_file(filepath, transformed_time, hours, minutes, seconds):
    """保存时间数据到文件"""
    with open(filepath, "w") as f:
        for i in range(len(transformed_time)):
            time_str = (f"{int(transformed_time[i][0])} {int(transformed_time[i][1])} "
                        f"{int(transformed_time[i][2])} {hours[i]} {minutes[i]} {seconds[i]}")
            f.write(time_str + "\n")


def do_preprocess(input_dir='./input_data', output_dir='./intermediate_data',
                  image_path=None):
    """
    执行预处理步骤
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    # 初始化配置字典
    config = {
        'ctrl_grid_m': 10,
        'ctrl_grid_n': 10,
        'ctrl_layers': 6,
        'check_grid_m': 20,
        'check_grid_n': 20,
        'iter_time': 20,
        'threshold': 0.0015
    }
    # 读取图像信息
    if image_path is None:
        image_path = os.path.join(input_dir, 'ZY3_data/zy3.tif')
    # 读取图像信息
    img = cv2.imread(image_path)
    h, w, _ = img.shape
    config['img_row'] = h
    config['img_col'] = w

    # 读取摄影瞬间对应的外方位元素
    zy3_dir = os.path.join(input_dir, 'ZY3_data')
    exter_element = exterior_orientation_elements.EOE(
        os.path.join(zy3_dir, "DX_ZY3_NAD_att.txt"),
        os.path.join(zy3_dir, "DX_ZY3_NAD_gps.txt"),
        os.path.join(zy3_dir, "DX_ZY3_NAD_imagingTime.txt")
    )

    # 计算天内时间增量
    delta_day = exter_element.transformed_times[:, 2] - exter_element.transformed_times[:, 2].astype(int)

    # 保存卫星位置
    gps_loc_path = os.path.join(output_dir, "gps_loc.npy")
    np.save(gps_loc_path, exter_element.interpolated_positions)

    # 获取高程范围
    dem_file = gdal.Open(os.path.join(input_dir, 'dem/output_hh.tif'))
    im_width = dem_file.RasterXSize
    im_height = dem_file.RasterYSize
    im_data = dem_file.ReadAsArray(0, 0, im_width, im_height)
    h_max = np.max(im_data)
    h_min = np.min(im_data)

    # 获取仿射变换参数
    transformer = dem_file.GetGeoTransform()

    # 添加高程信息到配置
    config['max_height'] = h_max.item()
    config['min_height'] = h_min.item()


    # 创建坐标转换函数
    revert_transform = create_revert_transform(transformer)

    # 保存扫描行对应utc时间
    hours, minutes, seconds = convert_delta_to_hms(delta_day)
    time_file_path = os.path.join(output_dir, "ac_time.txt")
    save_time_file(time_file_path, exter_element.transformed_times, hours, minutes, seconds)
    print("--------------------初始化与预处理已完成--------------------")
    print("\n")
    return {
        'config': config,
    }

