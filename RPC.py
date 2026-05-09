import numpy as np
import sys

class RPC:

    def __init__(self):
        """
        初始化RPC类，创建有理多项式系数
        row_numerator_coef, row_denominator_coef: 行方向的分子和分母多项式系数
        col_numerator_coef, col_denominator_coef: 列方向的分子和分母多项式系数
        """
        self.row_numerator_coef = np.ones(20)    # 行方向分子系数
        self.row_denominator_coef = np.ones(20)  # 行方向分母系数
        self.col_numerator_coef = np.ones(20)    # 列方向分子系数
        self.col_denominator_coef = np.ones(20)  # 列方向分母系数
        self.normalization_params = None         # 归一化参数

    def calculate_normalization_params(self, image_points, object_points):
        """
        计算像方和物方坐标的归一化参数

        参数:
            image_points: 像方坐标 (行, 列)
            object_points: 物方坐标 (X, Y, Z)
        返回:
            归一化参数列表 [col_center, row_center, col_scale, row_scale,
                       X_center, Y_center, Z_center, X_scale, Y_scale, Z_scale]
        """

        # 像方重心和尺度计算
        col_center = np.mean(image_points[:, 1])  # 列重心
        row_center = np.mean(image_points[:, 0])  # 行重心

        col_scale = max(np.max(image_points[:, 1]) - col_center, col_center - np.min(image_points[:, 1]))
        row_scale = max(np.max(image_points[:, 0]) - row_center, row_center - np.min(image_points[:, 0]))

        # 物方重心和尺度计算
        X_center = np.mean(object_points[:, 0])  # X重心
        Y_center = np.mean(object_points[:, 1])  # Y重心
        Z_center = np.mean(object_points[:, 2])  # Z重心

        X_scale = max(np.max(object_points[:, 0]) - X_center, X_center - np.min(object_points[:, 0]))
        Y_scale = max(np.max(object_points[:, 1]) - Y_center, Y_center - np.min(object_points[:, 1]))
        Z_scale = max(np.max(object_points[:, 2]) - Z_center, Z_center - np.min(object_points[:, 2]))

        return [col_center, row_center, col_scale, row_scale,
                X_center, Y_center, Z_center, X_scale, Y_scale, Z_scale]

    def build_polynomial_vector(self, X, Y, Z):
        """
        构建多项式向量

        参数:
            X, Y, Z: 物方坐标
        返回:
            多项式向量
        """
        l = len(X)
        return np.hstack([
            np.ones((l, 1)), Z, Y, X, Z*Y, Z*X, Y*X, Z**2, Y**2, X**2,
                                      Z*Y*X, Z**2*Y, Z**2*X, Y**2*Z, Y**2*X, Z*X**2, Y*X**2, Z**3, Y**3, X**3
        ])

    def _solve_axis_coefficients(self, vec, target):
        target = target.reshape(-1, 1)
        design_matrix = np.hstack([vec, -target * vec[:, 1:]])
        coefficients, _, _, _ = np.linalg.lstsq(design_matrix, target, rcond=None)
        coefficients = coefficients.flatten()
        numerator = coefficients[:20]
        denominator = np.ones(20)
        denominator[1:] = coefficients[20:]
        return numerator, denominator

    def _set_coefficients(self, row_num, row_den, col_num, col_den):
        self.row_numerator_coef = row_num.copy()
        self.row_denominator_coef = row_den.copy()
        self.col_numerator_coef = col_num.copy()
        self.col_denominator_coef = col_den.copy()

    def evaluate_fit(self, image_points, object_points):
        image_points_norm, object_points_norm = self.normalize_coordinates(
            image_points, object_points, self.normalization_params
        )
        predicted_norm = self.calculate_image_coordinates(object_points_norm)
        predicted = self.denormalize_image_points(predicted_norm, self.normalization_params)
        errors = predicted - image_points
        row_errors = errors[:, 0]
        col_errors = errors[:, 1]
        return {
            "num_points": len(image_points),
            "row_rmse": float(np.sqrt(np.mean(row_errors ** 2))),
            "col_rmse": float(np.sqrt(np.mean(col_errors ** 2))),
            "total_rmse": float(np.sqrt(np.mean(row_errors ** 2 + col_errors ** 2))),
            "row_max_error": float(np.max(np.abs(row_errors))),
            "col_max_error": float(np.max(np.abs(col_errors))),
            "row_errors": row_errors,
            "col_errors": col_errors,
        }

    def solve_adjustment_equation(self, image_points_norm, object_points_norm):
        """
        行列一同解算误差方程，计算RPC系数的改正数

        参数:
            image_points_norm: 归一化后的像方坐标
            object_points_norm: 归一化后的物方坐标
        返回:
            U: 系数改正数向量
            v: 残差向量
        """

        # 提取物方和像方坐标
        X = object_points_norm[:, 0].reshape(-1, 1)  # X坐标
        Y = object_points_norm[:, 1].reshape(-1, 1)  # Y坐标
        Z = object_points_norm[:, 2].reshape(-1, 1)  # Z坐标
        row = image_points_norm[:, 0].reshape(-1, 1)  # 行坐标
        col = image_points_norm[:, 1].reshape(-1, 1)  # 列坐标

        # 构建多项式向量
        vec = self.build_polynomial_vector(X, Y, Z)

        # 计算行方向误差方程系数
        B = vec @ self.row_denominator_coef.reshape(-1, 1)
        M = np.hstack([vec, -np.multiply(row, vec[:, 1:])])
        W_row = np.diag(1.0 / B.flatten())

        # 计算列方向误差方程系数
        D = vec @ self.col_denominator_coef.reshape(-1, 1)
        N = np.hstack([vec, -np.multiply(col, vec[:, 1:])])
        W_col = np.diag(1.0 / D.flatten())

        # 构建联合系数矩阵和权矩阵
        A = np.block([
            [M, np.zeros(N.shape)],
            [np.zeros(M.shape), N]
        ])
        W = np.block([
            [W_row, np.zeros(W_col.shape)],
            [np.zeros(W_row.shape), W_col]
        ])
        L = np.vstack([row, col])

        # 构建法方程矩阵
        normal_matrix = (((A.T @ W) @ W) @ A)
        det_val = np.linalg.det(normal_matrix)

        # 求解系数改正数和残差
        U = np.linalg.inv(normal_matrix) @ A.T @ W @ W @ L
        v = W @ A @ U - W @ L

        return U, v


    def solve_adjustment_equation_separate(self, image_points_norm, object_points_norm):
        """
        行列分别解算误差方程，计算RPC系数的改正数

        参数:
            image_points_norm: 归一化后的像方坐标
            object_points_norm: 归一化后的物方坐标
        返回:
            row_correction: 行方向系数改正数向量
            col_correction: 列方向系数改正数向量
            row_residuals: 行方向残差向量
            col_residuals: 列方向残差向量
        """
        # 提取物方和像方坐标
        X = object_points_norm[:, 0].reshape(-1, 1)  # X坐标
        Y = object_points_norm[:, 1].reshape(-1, 1)  # Y坐标
        Z = object_points_norm[:, 2].reshape(-1, 1)  # Z坐标
        row = image_points_norm[:, 0].reshape(-1, 1)  # 行坐标
        col = image_points_norm[:, 1].reshape(-1, 1)  # 列坐标

        # 构建多项式向量
        vec = self.build_polynomial_vector(X, Y, Z)

        # 计算行方向误差方程系数
        B = vec @ self.row_denominator_coef.reshape(-1, 1)
        M = np.hstack([vec, -np.multiply(row, vec[:, 1:])])
        W_row = np.diag(1.0 / B.flatten())

        # 计算列方向误差方程系数
        D = vec @ self.col_denominator_coef.reshape(-1, 1)
        N = np.hstack([vec, -np.multiply(col, vec[:, 1:])])
        W_col = np.diag(1.0 / D.flatten())

        # 分别构建行列方向法方程矩阵
        normal_matrix_row = ((M.T @ W_row) @ W_row) @ M
        normal_matrix_col = ((N.T @ W_col) @ W_col) @ N

        # 分别求解行列方向系数改正数和残差
        row_correction = np.linalg.inv(normal_matrix_row) @ M.T @ W_row @ W_row @ row
        col_correction = np.linalg.inv(normal_matrix_col) @ N.T @ W_col @ W_col @ col
        row_residuals = W_row @ M @ row_correction - W_row @ row
        col_residuals = W_col @ N @ col_correction - W_col @ col

        return row_correction, col_correction, row_residuals, col_residuals

    def initialize(self, image_points_norm, object_points_norm):
        """
        RPC系数初始化，使用最小二乘法求解初始系数

        参数:
            image_points_norm: 归一化后的像方坐标
            object_points_norm: 归一化后的物方坐标
        """
        # 提取物方和像方坐标
        X = object_points_norm[:, 0].reshape(-1, 1)
        Y = object_points_norm[:, 1].reshape(-1, 1)
        Z = object_points_norm[:, 2].reshape(-1, 1)
        row = image_points_norm[:, 0].reshape(-1, 1)
        col = image_points_norm[:, 1].reshape(-1, 1)

        # 构建多项式向量
        vec = self.build_polynomial_vector(X, Y, Z)

        # 构建误差方程系数矩阵
        M = np.hstack([vec, -np.multiply(row, vec[:, 1:])])
        N = np.hstack([vec, -np.multiply(col, vec[:, 1:])])

        # 构建联合系数矩阵
        A = np.block([
            [M, np.zeros(N.shape)],
            [np.zeros(M.shape), N]
        ])

        L = np.vstack([row, col])

        # 求解初始系数
        temp_init = np.linalg.inv(A.T @ A) @ A.T @ L

        # 更新系数
        self.row_numerator_coef = temp_init[0:20].flatten(order='F')
        self.row_denominator_coef[1:] = temp_init[20:39].flatten(order='F')
        self.col_numerator_coef = temp_init[39:59].flatten(order='F')
        self.col_denominator_coef[1:] = temp_init[59:78].flatten(order='F')


    def initialize_separate(self, image_points_norm, object_points_norm):
        """
        RPC系数分别初始化，行列方向分别使用最小二乘法求解初始系数

        参数:
            image_points_norm: 归一化后的像方坐标
            object_points_norm: 归一化后的物方坐标
        """
        # 提取物方和像方坐标
        X = object_points_norm[:, 0].reshape(-1, 1)
        Y = object_points_norm[:, 1].reshape(-1, 1)
        Z = object_points_norm[:, 2].reshape(-1, 1)
        row = image_points_norm[:, 0].reshape(-1, 1)
        col = image_points_norm[:, 1].reshape(-1, 1)

        # 构建多项式向量
        vec = self.build_polynomial_vector(X, Y, Z)

        # 构建误差方程系数矩阵
        M = np.hstack([vec, -np.multiply(row, vec[:, 1:])])
        N = np.hstack([vec, -np.multiply(col, vec[:, 1:])])

        # 分别求解行列方向初始系数
        row_coeffs_init = np.linalg.inv(M.T @ M) @ M.T @ row
        col_coeffs_init = np.linalg.inv(N.T @ N) @ N.T @ col

        # 更新系数
        self.row_numerator_coef = row_coeffs_init[0:20].flatten(order='F')
        self.row_denominator_coef[1:] = row_coeffs_init[20:39].flatten(order='F')
        self.col_numerator_coef = col_coeffs_init[0:20].flatten(order='F')
        self.col_denominator_coef[1:] = col_coeffs_init[20:39].flatten(order='F')


    def solve(self, image_points, object_points, max_iterations, threshold):
        """
        迭代求解RPC系数

        参数:
            image_points: 像方坐标
            object_points: 物方坐标
            max_iterations: 最大迭代次数
            threshold: 收敛阈值
        返回:
            row_num_coeffs, row_den_coeffs, col_num_coeffs, col_den_coeffs: 计算得到的RPC系数
            converged: 是否成功收敛
        """

        normalization_params = self.calculate_normalization_params(image_points, object_points)
        self.normalization_params = normalization_params

        image_points_norm, object_points_norm = self.normalize_coordinates(
            image_points, object_points, normalization_params
        )

        X = object_points_norm[:, 0].reshape(-1, 1)
        Y = object_points_norm[:, 1].reshape(-1, 1)
        Z = object_points_norm[:, 2].reshape(-1, 1)
        row = image_points_norm[:, 0]
        col = image_points_norm[:, 1]
        vec = self.build_polynomial_vector(X, Y, Z)

        row_num_coeffs, row_den_coeffs = self._solve_axis_coefficients(vec, row)
        col_num_coeffs, col_den_coeffs = self._solve_axis_coefficients(vec, col)
        self._set_coefficients(row_num_coeffs, row_den_coeffs, col_num_coeffs, col_den_coeffs)

        fit = self.evaluate_fit(image_points, object_points)
        print("RPC训练点回代精度:")
        print(f"行方向 RMSE: {fit['row_rmse']:.4f} 像素")
        print(f"列方向 RMSE: {fit['col_rmse']:.4f} 像素")
        print(f"总体 RMSE: {fit['total_rmse']:.4f} 像素")
        print(f"行方向最大误差: {fit['row_max_error']:.4f} 像素")
        print(f"列方向最大误差: {fit['col_max_error']:.4f} 像素")

        converged = fit["row_rmse"] < 1.0 and fit["col_rmse"] < 1.0
        return row_num_coeffs, row_den_coeffs[1:], col_num_coeffs, col_den_coeffs[1:], converged

    # 行列分别解算
    def solve_separate(self, image_points, object_points, max_iterations, threshold):
        """
         分别迭代求解行列方向RPC系数

         参数:
             image_points: 像方坐标
             object_points: 物方坐标
             max_iterations: 最大迭代次数
             threshold: 收敛阈值
         返回:
             row_num_coeffs, row_den_coeffs, col_num_coeffs, col_den_coeffs: 计算得到的RPC系数
             converged: 是否成功收敛
         """

        # 计算归一化参数
        normalization_params = self.calculate_normalization_params(image_points, object_points)
        self.normalization_params = normalization_params

        # 对像方和物方坐标进行归一化
        image_points_norm, object_points_norm = self.normalize_coordinates(
            image_points, object_points, normalization_params
        )

        # 初始化系数
        self.initialize_separate(image_points_norm, object_points_norm)

        iteration_count = 1

        #循环迭代
        for _ in range(max_iterations):
            # 一次迭代求解
            row_correction, col_correction, row_residuals, col_residuals = (
                self.solve_adjustment_equation_separate(image_points_norm, object_points_norm)
            )

            # 提取系数
            row_num_coeffs = row_correction[0:20].flatten(order='F')
            row_den_coeffs = row_correction[20:39].flatten(order='F')
            col_num_coeffs = col_correction[0:20].flatten(order='F')
            col_den_coeffs = col_correction[20:39].flatten(order='F')

            # 输出迭代信息
            print(np.max(np.abs(self.row_numerator_coef - row_num_coeffs)))
            print(np.max(np.abs(self.row_denominator_coef[1:] - row_den_coeffs)))
            print(np.max(np.abs(self.col_numerator_coef - col_num_coeffs)))
            print(np.max(np.abs(self.col_denominator_coef[1:] - col_den_coeffs)))
            print('——————————————————')

            # 检查是否收敛
            if ((np.abs(self.row_numerator_coef - row_num_coeffs) < threshold).all() and
                    (np.abs(self.row_denominator_coef[1:] - row_den_coeffs) < threshold).all() and
                    (np.abs(self.col_numerator_coef - col_num_coeffs) < threshold).all() and
                    (np.abs(self.col_denominator_coef[1:] - col_den_coeffs) < threshold).all()):
                print(f'迭代次数: {iteration_count}')
                return row_num_coeffs, row_den_coeffs, col_num_coeffs, col_den_coeffs, True
            else:
                # 更新系数
                self.row_numerator_coef = row_num_coeffs
                self.row_denominator_coef[1:] = row_den_coeffs
                self.col_numerator_coef = col_num_coeffs
                self.col_denominator_coef[1:] = col_den_coeffs

            iteration_count += 1

        # 未收敛返回空结果
        return np.array([]), np.array([]), np.array([]), np.array([]), False

    def save_results(self, path):
        """
        保存RPC模型参数到文本文件

        参数:
            path: 文件保存路径
        """
        with open(f'{path}/rpc_results.txt', 'w') as f:
            # 重排归一化参数顺序
            params = np.ones(10)
            params[0] = self.normalization_params[1]    # LINE_OFF
            params[1] = self.normalization_params[0]    # SAMP_OFF
            params[2] = self.normalization_params[4]    # LAT_OFF
            params[3] = self.normalization_params[5]    # LONG_OFF
            params[4] = self.normalization_params[6]    # HEIGHT_OFF
            params[5] = self.normalization_params[3]    # LINE_SCALE
            params[6] = self.normalization_params[2]    # SAMP_SCALE
            params[7] = self.normalization_params[7]    # LAT_SCALE
            params[8] = self.normalization_params[8]    # LONG_SCALE
            params[9] = self.normalization_params[9]    # HEIGHT_SCALE

            # 保存归一化参数
            param_names = [
                'LINE_OFF: ', 'SAMP_OFF: ', 'LAT_OFF: ', 'LONG_OFF: ', 'HEIGHT_OFF: ',
                'LINE_SCALE: ', 'SAMP_SCALE: ', 'LAT_SCALE: ', 'LONG_SCALE: ', 'HEIGHT_SCALE: '
            ]
            param_units = [
                ' pixels', ' pixels', ' degrees', ' degrees', ' meters',
                ' pixels', ' pixels', ' degrees', ' degrees', ' meters'
            ]
            for i in range(10):
                f.write(f"{param_names[i]}{params[i]}{param_units[i]}\n")

            # 保存RPC系数
            coeff_names = ['LINE_NUM_COEFF_', 'LINE_DEN_COEFF_', 'SAMP_NUM_COEFF_', 'SAMP_DEN_COEFF_']
            coeffs = [self.row_numerator_coef, self.row_denominator_coef,
                      self.col_numerator_coef, self.col_denominator_coef]

            for name_idx, coeff in enumerate(coeffs):
                for i in range(20):
                    f.write(f"{coeff_names[name_idx]}{i+1}:    {coeff[i]}\n")


    def save_npy(self, path):
        """
        保存RPC模型参数到NumPy文件

        参数:
            path: 文件保存路径
        """
        coeff_path = f'{path}/coeff.npy'
        params_path = f'{path}/params.npy'

        # 保存归一化参数
        np.save(params_path, self.normalization_params)

        # 重塑系数为列向量
        row_num_col = self.row_numerator_coef.reshape(-1, 1)
        row_den_col = self.row_denominator_coef.reshape(-1, 1)
        col_num_col = self.col_numerator_coef.reshape(-1, 1)
        col_den_col = self.col_denominator_coef.reshape(-1, 1)

        # 合并并保存所有系数
        coeff = np.hstack((row_num_col, row_den_col, col_num_col, col_den_col))
        np.save(coeff_path, coeff)

    def normalize_coordinates(self, image_points, object_points, params):
        """
        使用给定的归一化参数对像方和物方坐标归一化

        参数:
            image_points: 像方坐标
            object_points: 物方坐标
            params: 归一化参数
        返回:
            归一化后的像方和物方坐标
        """
        # 像方坐标归一化
        image_points_norm = image_points.astype(np.float64)
        image_points_norm[:, 1] = (image_points_norm[:, 1] - params[0]) / params[2]  # 列
        image_points_norm[:, 0] = (image_points_norm[:, 0] - params[1]) / params[3]  # 行

        # 物方坐标归一化
        object_points_norm = object_points.astype(np.float64)
        object_points_norm[:, 0] = (object_points_norm[:, 0] - params[4]) / params[7]  # X
        object_points_norm[:, 1] = (object_points_norm[:, 1] - params[5]) / params[8]  # Y
        object_points_norm[:, 2] = (object_points_norm[:, 2] - params[6]) / params[9]  # Z

        return image_points_norm, object_points_norm

    def denormalize_image_points(self, image_points_norm, params):
        """
        将归一化的像方坐标转换回原始坐标

        参数:
            image_points_norm: 归一化的像方坐标
            params: 归一化参数
        返回:
            原始像方坐标
        """
        image_points_orig = image_points_norm.copy()
        image_points_orig[:, 1] = image_points_orig[:, 1] * params[2] + params[0]  # 列
        image_points_orig[:, 0] = image_points_orig[:, 0] * params[3] + params[1]  # 行
        return image_points_orig

    def calculate_image_coordinates(self, object_points):
        """
        利用RPC模型正解计算像方坐标

        参数:
            object_points: 物方坐标 (X, Y, Z)
        返回:
            像方坐标 (行, 列)
        """
        # 提取物方坐标
        X = object_points[:, 0].reshape(-1, 1)
        Y = object_points[:, 1].reshape(-1, 1)
        Z = object_points[:, 2].reshape(-1, 1)

        # 构建多项式向量
        vec = self.build_polynomial_vector(X, Y, Z)

        # 计算行列坐标
        row = np.divide(vec @ self.row_numerator_coef, vec @ self.row_denominator_coef)
        col = np.divide(vec @ self.col_numerator_coef, vec @ self.col_denominator_coef)

        return np.vstack((row, col)).T



    def calculate_image_coordinates_binary(self, object_points, gps_loc, R_j2w, R_b2j, ux):
        """
        使用二分法计算物方点对应的像方点坐标

        参数:
            object_points: 待检查的物方点坐标
            gps_loc: GPS位置数据
            R_j2w: J2000到WGS84坐标系转换矩阵
            R_b2j: 本体到J2000坐标系转换矩阵
            ux: 视向量
        返回:
            像方点坐标(行, 列)和有效的物方点
        """
        row_coords = []    # 存储行坐标
        col_coords = []    # 存储列坐标
        invalid_indices = []    # 存储无效点索引

        total_points = gps_loc.shape[0]    # 位置数据数量

        # 遍历每个物方点
        for i in range(len(object_points)):
            ground_point = object_points[i, :]
            start_idx = 0                   # 起始索引
            end_idx = total_points - 1      # 结束索引
            iteration_continues = True

            # 二分法搜索对应的像方点
            while iteration_continues:
                mid_idx = int((start_idx + end_idx) / 2)  # 中间索引

                # 计算三个位置的像方坐标
                x_start, y_start = self.calculate_image_point_collinearity(
                    start_idx, R_j2w, R_b2j, ground_point, gps_loc)
                x_mid, y_mid = self.calculate_image_point_collinearity(
                    mid_idx, R_j2w, R_b2j, ground_point, gps_loc)
                x_end, y_end = self.calculate_image_point_collinearity(
                    end_idx, R_j2w, R_b2j, ground_point, gps_loc)

                # 判断点是否有效
                if (x_start < 0 and x_mid < 0 and x_end < 0) or (x_start > 0 and x_mid > 0 and x_end > 0):
                    iteration_continues = False
                    invalid_indices.append(i)
                else:
                    # 二分搜索
                    if x_start * x_mid <= 0:
                        end_idx = mid_idx
                    elif x_mid * x_end <= 0:
                        start_idx = mid_idx
                    else:
                        start_idx = int((start_idx + mid_idx) / 2)
                        end_idx = int((end_idx + mid_idx) / 2)

                    # 判断是否结束迭代
                    if abs(end_idx - start_idx) <= 1:
                        iteration_continues = False
                        row_coords.append(int(mid_idx))
                        col_coords.append(int(np.argmin(np.abs(y_mid - ux[1, :]))))

        # 返回结果，行列坐标和有效物方点
        valid_points = np.delete(object_points, invalid_indices, axis=0)
        return np.vstack((row_coords, col_coords)).T.astype(np.float64), valid_points

    def calculate_image_point_collinearity(self, time_index, R_j2w, R_b2j, ground_point, gps_loc):
        """
        计算严密像点坐标（共线条件方程）

        参数:
            time_index: 时间索引
            R_j2w: J2000到WGS84坐标系转换矩阵
            R_b2j: 本体到J2000坐标系转换矩阵
            ground_point: 地面点坐标
            gps_loc: 卫星GPS位置
        返回:
            像方点坐标 (x, y)
        """
        satellite_position = gps_loc[time_index]  # 卫星位置

        # 计算旋转矩阵
        rotation_matrix = R_j2w[time_index] @ R_b2j[time_index]
        rotation_matrix_inv = np.linalg.inv(rotation_matrix)

        # 计算地面点在相机坐标系中的坐标
        camera_coords = rotation_matrix_inv @ (ground_point - satellite_position)

        # 计算像平面坐标
        x = -camera_coords[0] / camera_coords[2]
        y = -camera_coords[1] / camera_coords[2]

        return x, y

    def denormalize_object_points(self, object_points_norm, params):
        """
        将归一化的物方坐标转换回原始坐标

        参数:
            object_points_norm: 归一化的物方坐标
            params: 归一化参数
        返回:
            原始物方坐标
        """
        object_points_orig = object_points_norm.copy()
        object_points_orig[:, 0] = object_points_orig[:, 0] * params[7] + params[4]  # X
        object_points_orig[:, 1] = object_points_orig[:, 1] * params[8] + params[5]  # Y
        object_points_orig[:, 2] = object_points_orig[:, 2] * params[9] + params[6]  # Z
        return object_points_orig

    def initialize_from_external(self, coefficients, normalization_params):
        """
        从外部数据初始化RPC模型参数

        参数:
            coefficients: RPC系数矩阵
            normalization_params: 归一化参数
        """
        self.normalization_params = normalization_params
        self.row_numerator_coef = coefficients[:, 0]
        self.row_denominator_coef = coefficients[:, 1]
        self.col_numerator_coef = coefficients[:, 2]
        self.col_denominator_coef = coefficients[:, 3]