import numpy as np
import math
from scipy.spatial.transform import Rotation as R

class Rotation:

    def __init__(self, path_Ru, path_Direct, path_rot, exter_element):
        """
        相机到本体坐标系 校准矩阵
        本体坐标系到J2000坐标系
        J2000坐标系到WGS84坐标系
        指向角文件
        初始视向量
        """
        self.Ru = self._load_Ru(path_Ru)
        self.R_b2j = R.from_quat(exter_element.interpolated_quaternions).as_matrix()
        self.R_j2w = self._load_Rj2w(path_rot)
        direct_data = self._load_direct_data(path_Direct)
        self.ux = self._get_ux(direct_data)

    def _load_direct_data(self, path):
        return np.loadtxt(path, usecols=(1, 2), skiprows=1)

    def _load_Ru(self, path):
        """
        加载并计算相机到本体坐标系的校准矩阵
        基于俯仰角(phi)、横滚角(omega)和偏航角(kappa)
        """
        with open(path) as f:
            data = f.readlines()

        # 提取角度
        p = float(data[1].split('=', 1)[1])
        r = float(data[3].split('=', 1)[1])
        y = float(data[5].split('=', 1)[1])
        # 预计算三角函数值
        cos_p, sin_p = np.cos(p), np.sin(p)
        cos_r, sin_r = np.cos(r), np.sin(r)
        cos_y, sin_y = np.cos(y), np.sin(y)

        # 计算旋转矩阵
        R_phi = np.array([
            [cos_p, 0, -sin_p],
            [0, 1, 0],
            [sin_p, 0, cos_p]
        ])
        R_omega = np.array([
            [1, 0, 0],
            [0, cos_r, -sin_r],
            [0, sin_r, cos_r]
        ])
        R_kappa = np.array([
            [cos_y, -sin_y, 0],
            [sin_y, cos_y, 0],
            [0, 0, 1]
        ])

        # 组合旋转（矩阵乘法）
        return R_phi @ R_omega @ R_kappa

    def _load_Rj2w(self, path):
        """加载J2000到WGS84的转换矩阵，增强版"""
        try:
            # 尝试直接使用numpy加载
            data = np.loadtxt(path)
            if data.shape[1] == 9:
                # 直接重塑为所需形状
                return data.reshape(-1, 3, 3)
        except Exception as e:
            print(f"使用numpy加载失败: {e}")

        # 如果numpy加载失败，使用手动解析
        matrices = []
        with open(path) as f:
            for i, line in enumerate(f):
                # 移除行尾的空白字符
                line = line.strip()
                if not line:  # 跳过空行
                    continue

                # 分割并转换为浮点数
                elements = [float(x) for x in line.split()]

                # 检查每行是否包含9个元素
                if len(elements) != 9:
                    print(f"警告: 第{i + 1}行元素数量不是9: {len(elements)}")
                    continue

                # 将9个元素重构为3x3矩阵并添加到列表中
                matrices.append(np.array(elements).reshape(3, 3))

        if not matrices:
            raise ValueError("没有有效的矩阵数据")

        # 返回所有3x3矩阵的数组
        return np.array(matrices)

    def _get_ux(self, direct_data):
        """
        计算初始视向量

        参数:
            direct_data: 指向角数据 (垂轨指向角, 沿轨指向角)
        返回:
            ux: 初始视向量 (3,N)
        """
        length = len(direct_data)
        # 计算角度的正切值并与-1堆叠形成视向量
        return np.vstack([
            np.tan(direct_data[:, 1]),  # 垂轨指向角
            np.tan(direct_data[:, 0]),  # 沿轨指向角
            -np.ones(length)  # 负Z方向
        ])

    def _solve_quadratic(self, a, b, c):
        """
        求解二次方程 ax² + bx + c = 0 的最大根

        参数:
            a, b, c: 二次方程系数
        返回:
            最大根，如果有实根；否则返回错误信息
        """
        if a == 0:
            return -c / b if b != 0 else "无解"

        delta = b ** 2 - 4 * a * c

        if delta < 0:
            return "无实根"

        elif delta == 0:
            return -b / (2 * a)

        else:
            sqrt_delta = math.sqrt(delta)
            x1 = (-b + sqrt_delta) / (2 * a)
            x2 = (-b - sqrt_delta) / (2 * a)
            return max(x1, x2)

    #比例系数
    def _get_scale_factor(self, UX, PX, h):
        """
        计算比例系数

        参数:
            UX: 旋转后的视向量
            PX: 卫星坐标
            h: 高程值
        返回:
            比例系数m
        """
        # WGS84椭球参数
        A = 6378137 + h  # 长半轴加高程
        B = 6356752.3142 + h  # 短半轴加高程

        # 二次函数系数
        a = (UX[0] ** 2 + UX[1] ** 2) / A ** 2 + UX[2] ** 2 / B ** 2
        b = 2 * ((UX[0] * PX[0] + UX[1] * PX[1]) / A ** 2 + UX[2] * PX[2] / B ** 2)
        c = (PX[0] ** 2 + PX[1] ** 2) / A ** 2 + PX[2] ** 2 / B ** 2 - 1

        # 求解二次方程
        m = self._solve_quadratic(a, b, c)
        if isinstance(m, str):
            print(f'无解 a:{a} b:{b} c:{c}')
            return 0  # 无解时返回0

        return m

    def get_XYZ(self, ux, R1, R2, PX, h):
        """
        计算地面点坐标

        参数:
            ux: 旋转前的视向量
            R1: 本体坐标系到J2000坐标系的转换矩阵
            R2: J2000坐标系到WGS84坐标系的转换矩阵
            PX: 卫星位置坐标
            h: 虚拟格网点高程
        返回:
            地面点坐标XYZ
        """

        # 确保输入为列向量
        ux = ux.reshape(-1, 1)
        PX = PX.reshape(-1, 1)

        # 坐标系转换过程
        U = self.Ru @ ux  # 相机坐标系到本体坐标系
        U = R1 @ U  # 本体坐标系到J2000坐标系
        UX = R2 @ U  # J2000坐标系到WGS84坐标系

        m = self._get_scale_factor(UX, PX, h)

        # 计算地面点坐标
        XYZ = PX + UX * m

        return XYZ

    def wgs84_to_gcs(self, XYZ):
        """
        将WGS84坐标系坐标(X,Y,Z)转换为大地坐标(纬度,经度,高程)

        参数:
            XYZ: WGS84坐标系坐标
        返回:
            BLH: 大地坐标(纬度,经度,高程)
        """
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
            H = XYZ[:, 2] / np.sin(B) - N * (1 - e2)  # 高程

            # 更新纬度值
            B_new = np.arctan(XYZ[:, 2] * (N + H) / ((N * (1 - e2) + H) * np.sqrt(XYZ[:, 0] ** 2 + XYZ[:, 1] ** 2)))

            # 判断收敛条件
            if np.max(np.abs(B - B_new)) < 1e-7:
                break

            B = B_new

        # 将弧度转换为角度
        B_deg = B * 180 / pi
        L_deg = L * 180 / pi

        # 角度范围调整（0-360度）
        B_deg[B_deg < 0] += 180
        L_deg[L_deg < 0] += 180

        # 构建结果数组
        BLH = np.zeros((len(B), 3))
        BLH[:, 0] = B_deg  # 纬度
        BLH[:, 1] = L_deg  # 经度
        BLH[:, 2] = H  # 高程

        return BLH

    def wgs84_to_gcs2(self, XYZ):
        """
        第二种方法将WGS84坐标系坐标(X,Y,Z)转换为大地坐标(纬度,经度,高程)

        参数:
            XYZ: WGS84坐标系坐标
        返回:
            BLH: 大地坐标(纬度,经度,高程)
        """

        # WGS84椭球参数
        a = 6378137.0
        b = 6356752.314
        e2 = (a ** 2 - b ** 2) / a ** 2
        pi = np.pi

        # 初始化经纬度计算
        L = np.arctan2(XYZ[:, 1], XYZ[:, 0])
        B = np.arctan(XYZ[:, 2] / np.sqrt(XYZ[:, 0] ** 2 + XYZ[:, 1] ** 2))

        # 迭代计算纬度和高程
        for i in range(100):
            N = a / np.sqrt(1 - e2 * np.sin(B) ** 2)
            horizontal_dist = np.sqrt(XYZ[:, 0] ** 2 + XYZ[:, 1] ** 2)
            H = horizontal_dist / np.cos(B) - N

            # 更新纬度值
            B_new = np.arctan((XYZ[:, 2] + N * e2 * np.sin(B)) / horizontal_dist)

            # 判断收敛条件
            if np.max(np.abs(B - B_new)) < 1e-7:
                print('坐标转换成功！')
                break

            B = B_new

        # 将弧度转换为角度
        B_deg = B * 180 / pi
        L_deg = L * 180 / pi

        # 角度范围调整
        B_deg[B_deg < 0] += 180
        L_deg[L_deg < 0] += 180

        # 构建结果数组
        BLH = np.zeros((len(B), 3))
        BLH[:, 0] = B_deg  # 纬度
        BLH[:, 1] = L_deg  # 经度
        BLH[:, 2] = H  # 高程

        return BLH

    def gcs_to_wgs84(self, BLH):
        """
        将大地坐标(纬度,经度,高程)转换为WGS84坐标系坐标(X,Y,Z)

        参数:
            BLH: 大地坐标(纬度,经度,高程)
        返回:
            XYZ: WGS84坐标系坐标
        """
        # WGS84椭球参数
        a = 6378137.0
        b = 6356752.3141
        e2 = 1 - (b / a) ** 2
        pi = np.pi

        # 提取纬度、经度、高程
        B = BLH[:, 0]
        L = BLH[:, 1]
        H = BLH[:, 2]

        # 将角度转换为弧度
        L_rad = L * np.pi / 180
        B_rad = B * np.pi / 180

        # 计算卯酉圈曲率半径
        N = a / np.sqrt(1 - e2 * np.sin(B_rad) ** 2)

        # 计算XYZ坐标
        X = (N + H) * np.cos(B_rad) * np.cos(L_rad)
        Y = (N + H) * np.cos(B_rad) * np.sin(L_rad)
        Z = (N * (1 - e2) + H) * np.sin(B_rad)

        # 组合结果
        return np.vstack((X, Y, Z)).T
