import numpy as np
from astropy import units as u
from astropy.time import Time
from astropy.coordinates import GCRS, ITRS, CartesianRepresentation
import os
import time

def astropy(time_array):
    """
    使用Astropy库计算ECI到ECEF的转换矩阵

    参数:
        time_array: 包含时间信息的数组 [year, month, day, hour, minute, second]

    返回:
        dcm: 转换矩阵
    """
    year, month, day, hour, minute, second = time_array

    # 创建时间对象
    time_str = f"{int(year)}-{int(month):02d}-{int(day):02d}T{int(hour):02d}:{int(minute):02d}:{second:06.3f}"
    t = Time(time_str, format='isot', scale='utc')

    # 创建单位向量
    unit_vectors = np.eye(3)

    # 在ECI坐标系中表示这些向量
    eci_coords = GCRS(CartesianRepresentation(unit_vectors * u.m), obstime=t)

    # 转换到ECEF坐标系
    ecef_coords = eci_coords.transform_to(ITRS(obstime=t))

    # 提取转换矩阵
    ecef_vectors = ecef_coords.cartesian.xyz.value

    # 这里不转置，直接使用原始矩阵
    dcm = ecef_vectors

    return dcm
def generate_rot(input_dir='intermediate_data', output_dir='intermediate_data',
                 ac_time_file='ac_time.txt', rot_file='rot.txt'):
    """
    读取时间数据并生成旋转矩阵文件
    参数:
        input_dir (str): 输入目录，包含ac_time.txt文件
        output_dir (str): 输出目录，用于保存rot.txt文件
        ac_time_file (str): 时间数据文件名
        rot_file (str): 输出的旋转矩阵文件名

    返回:
        str: 生成的旋转矩阵文件的完整路径
    """

    # 读取时间数据
    ac_time_path = os.path.join(input_dir, ac_time_file)
    ac_time_data = np.loadtxt(ac_time_path)

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 创建输出文件路径
    rot_path = os.path.join(output_dir, rot_file)
    with open(rot_path, 'w') as fid:
        # 遍历每个时间点
        for i in range(len(ac_time_data)):
            # 获取当前时间点
            time_row = ac_time_data[i]

            # 计算ECI到ECEF的转换矩阵
            dcm = astropy(time_row)

            # 按列主序展平矩阵
            line_dcm = dcm.flatten()

            # 写入文件
            line_str = " ".join([f"{val:.6f}" for val in line_dcm]).strip()
            fid.write(line_str + "\n")
    print("--------------------旋转矩阵已计算完成，结果已写入--------------------")
    print("\n")
    return rot_path