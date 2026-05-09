# 本函数是外方位元素处理的核心工具，负责
# ①数据加载：读取卫星姿态、GPS位置和成像时间数据
# ②时间转换：将成像时间转换为标准日期时间格式
# ③姿态内插：对离散的姿态内插，获得每个成像时刻对应的内插姿态四元数
# ④GPS位置和速度，回每个成像时刻对应的内插位置和速度
import numpy as np
import re
from scipy import interpolate


class EOE:

    def __init__(self, attitude_data_path, gps_data_path, image_time_path):
        """
        初始化外方位元素处理类

        参数:
            attitude_data_path: 姿态数据文件路径
            gps_data_path: GPS数据文件路径
            image_time_path: 成像时间文件路径
        """
        # 从数据文件读取加载三种数据
        self.image_times = self.load_image_times(image_time_path)
        self.gps_positions, self.gps_times = self.load_gps_data(gps_data_path)
        self.attitude_quaternions, self.attitude_times = self.load_attitude_data(attitude_data_path)

        # 转换为标准时间
        self.transformed_times = self.transform_time(self.image_times)

        # 执行内插计算
        self.interpolated_quaternions = self.interpolate_attitude(
            self.image_times, self.attitude_quaternions, self.attitude_times)
        self.interpolated_positions, self.interpolated_velocities = self.interpolate_gps(
            self.image_times, self.gps_positions, self.gps_times)

    def load_gps_data(self, gps_data_path):

        #.gps数据的格式为：

        """
        gpsData_01 =
        #{
            timeCode = 131862356.0000000000 ;
            dateTime = "2013 03 07 04:25:56.000000" ;
            PX = -2542786.9226337620 ;
            PY = 5315041.8949657725 ;
            PZ = 3775775.5032639573 ;
            VX = 3238.8209067599 ;
            VY = -2912.6275659467 ;
            VZ = 6267.1084356481 ;
        }
        """
        #我们根据“{ }”为分割，读取{ }之中的数据，我们只需要从}切断字符串就好了
        #根据上面的格式，我们知道{}中一共有8个数据；timeCode，dateTime，PX,PY,PZ,VX,VY,VZ
        # 读取整个文件内容，并移除换行符
        # 读取整个文件内容，并移除换行符
        with open(gps_data_path, "r") as file:
            data = file.read().replace("\n", "")

        # 按 '}' 分割数据块并去掉最后一个空的元素
        data_blocks = data.split("}")[:-1]

        # 定义gps_data矩阵，shape = (n, 6); 存放位置和速度数据
        gps_data = np.zeros((len(data_blocks), 6))
        gps_times = np.zeros((len(data_blocks), 1))

        # 定义正则表达式匹配各项数据
        pattern = re.compile(
            r"timeCode\s*=\s*(\S+)\s*;.*PX\s*=\s*(-?\S+)\s*;.*PY\s*=\s*(\S+)\s*;.*PZ\s*=\s*(\S+)\s*;.*VX\s*=\s*(\S+)\s*;.*VY\s*=\s*(\S+)\s*;.*VZ\s*=\s*(\S+)")

        # 逐个解析每个数据块
        for i, block in enumerate(data_blocks):
            match = pattern.search(block)
            if match:
                # 提取匹配到的各项数据
                gps_times[i] = float(match.group(1))
                gps_data[i] = [float(match.group(j)) for j in range(2, 8)]

        return gps_data, gps_times

    def load_attitude_data(self, attitude_data_path):
        #.att数据的格式为：
        """
        attData_01 =
        {
            timeCode = 131862356.2500000000 ;
            dateTime = "2013 03 07 04:25:56.250000" ;
            eulor1 = 0.00000000 ;
            eulor2 = 0.00000000 ;
            eulor3 = -3.18281274 ;
            roll_velocity = 0.00000000 ;
            pitch_velocity = 0.00000000 ;
            yaw_velocity = 0.00000000 ;
            q1 = 0.00362572 ;
            q2 = 0.87711718 ;
            q3 = 0.10654644 ;
            q4 = -0.46829495 ;
        }
        """
        # 读取整个文件内容并去除换行符
        with open(attitude_data_path, "r") as file:
            data = file.read().replace("\n", "")

        # 按 '}' 分割数据块并去掉最后一个空的元素
        data_blocks = data.split("}")[:-1]

        # 定义attitude_quaternions矩阵，shape = (n, 4); 存放四元数数据
        attitude_quaternions = np.zeros((len(data_blocks), 4))
        attitude_times = np.zeros((len(data_blocks), 1))

        # 定义正则表达式匹配各项数据
        pattern = re.compile(
            r"timeCode\s*=\s*(\S+)\s*;.*q1\s*=\s*(-?\S+)\s*;.*q2\s*=\s*(-?\S+)\s*;.*q3\s*=\s*(-?\S+)\s*;.*q4\s*=\s*(-?\S+)")


        # 逐个解析每个数据块
        for i, block in enumerate(data_blocks):
            match = pattern.search(block)
            if match:
                # 提取匹配到的各项数据
                attitude_times[i] = float(match.group(1))
                attitude_quaternions[i] = [float(match.group(j)) for j in range(2, 6)]

        return attitude_quaternions, attitude_times

    def load_image_times(self, image_time_path):  # 读取时间文件
        """
        0	         131862405.00037193000000000000	         131862405.00037193000000000000
        1	         131862405.00074387000000000000	         0.00037193298339843750
        """
        image_times = np.loadtxt(image_time_path, usecols=1, skiprows=1)
        return image_times

    def transform_time(self, image_times):
        """
        将成像时间转换为标准日期时间格式

        参数:
            image_times: 成像时间数组
        返回:
            transformed_times: 转换后的标准日期时间数组
        """
        # att中的attData_01的timeCode作为基准时间
        base_time_code = 131862356.2500000000
        base_datetime = np.array([[2013, 3, 7 + 4.0 / 24 + 25 / (24 * 60) + 56.25 / (24 * 60 * 60)]])

        # 通过广播调整日期的秒部分
        time_diff_days = (image_times - base_time_code) / (24 * 60 * 60)  # 转换成天数
        transformed_times = np.tile(base_datetime, (len(image_times), 1))
        transformed_times[:, -1] += time_diff_days

        return transformed_times

    def interpolate_attitude(self, image_times, attitude_quaternions, attitude_times):
        """
        对姿态四元数进行球面线性插值(SLERP)

        参数:
            image_times: 成像时刻数组
            attitude_quaternions: 存放各离散时刻四元数的矩阵
            attitude_times: 存放与attitude_quaternions对应的时间码
        返回:
            interpolated_quaternions: 每个成像时刻对应的四元数 shape=(n, 4)
        """
        # 确保时间数组是一维的
        attitude_times_1d = attitude_times.flatten()
        image_times_1d = np.asarray(image_times).flatten()

        time_interval = 0.25  # 时间间隔

        # 计算索引，添加简单的边界检查
        max_index = len(attitude_times_1d) - 2
        indices = np.minimum(((image_times_1d - attitude_times_1d[0]) // time_interval).astype(int), max_index)

        # 获取插值所需的时间点和四元数
        t0 = attitude_times_1d[indices]
        t1 = attitude_times_1d[indices + 1]
        t = image_times_1d

        q0 = attitude_quaternions[indices]
        q1 = attitude_quaternions[indices + 1]

        # 计算四元数内积
        dot_products = np.sum(q0 * q1, axis=1)

        # 如果内积为负，反转第二个四元数的符号以保证最短路径
        for i in range(len(dot_products)):
            if dot_products[i] < 0:
                q1[i] = -q1[i]
                dot_products[i] = -dot_products[i]

        # 计算夹角theta
        theta = np.arccos(np.clip(dot_products, -1.0, 1.0))
        sin_theta = np.sin(theta)

        # 计算时间比例
        t_ratio = (t - t0) / (t1 - t0)

        # 初始化结果数组
        interpolated_quaternions = np.zeros_like(q0)

        # 对每个点单独计算
        for i in range(len(image_times_1d)):
            if sin_theta[i] > 1e-6:
                # 使用球面线性插值(SLERP)
                weight0 = np.sin(theta[i] * (1.0 - t_ratio[i])) / sin_theta[i]
                weight1 = np.sin(theta[i] * t_ratio[i]) / sin_theta[i]
            else:
                # 角度很小，使用线性插值
                weight0 = 1.0 - t_ratio[i]
                weight1 = t_ratio[i]

            interpolated_quaternions[i] = weight0 * q0[i] + weight1 * q1[i]

        return interpolated_quaternions

    def interpolate_gps(self, image_times, gps_data, gps_times):
        """
        对GPS位置和速度数据进行三次样条插值

        参数:
            image_times: 成像时刻数组
            gps_data: 位置和速度数据矩阵 shape=(n, 6)
            gps_times: 对应的时间码
        返回:
            interpolated_positions: 每个成像时刻对应的位置向量 shape=(n, 3)
            interpolated_velocities: 每个成像时刻对应的速度向量 shape=(n, 3)
        """

        #gpsData_time实际上就是一个一维数组，他是一个只有一列的二维数组（因为有很多个时间戳）、
        # 所以为了方便我们直接把他转换成一个一维数组进行计算
        # 将二维的 gpsData_time 转换为一维数组
        gps_times_1d = gps_times.flatten()
        image_times_1d = np.asarray(image_times).flatten()

        # 检查输入数据是否有足够的点进行插值
        if len(gps_times_1d) < 4:
            raise ValueError("需要至少4个点进行三次样条插值")

        # 创建结果数组
        num_points = len(image_times_1d)
        interpolated_positions = np.zeros((num_points, 3))
        interpolated_velocities = np.zeros((num_points, 3))

        #使用CubicSpline进行插值：
        # 它提供了很好的平滑性，减少了数据噪声的影响
        # 保证了一阶和二阶导数的连续性，这与物理运动特性一致（位置、速度、加速度连续）
        # SciPy的实现数值稳定性好
        # 对每个维度分别进行插值
        for dimension in range(3):
            # 提取位置和速度数据
            position_data = gps_data[:, dimension]
            velocity_data = gps_data[:, dimension + 3]

            # 创建插值函数
            position_interpolator = interpolate.CubicSpline(gps_times_1d, position_data)
            velocity_interpolator = interpolate.CubicSpline(gps_times_1d, velocity_data)

            # 计算插值结果
            interpolated_positions[:, dimension] = position_interpolator(image_times_1d)
            interpolated_velocities[:, dimension] = velocity_interpolator(image_times_1d)

        return interpolated_positions, interpolated_velocities
