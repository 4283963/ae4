import asyncio
import json
import random
import math
import numpy as np
from websockets.server import serve


# ============================================================
# 桥梁物理参数
# ============================================================
BRIDGE_SEGMENTS = 10          # 桥梁分段数
SPAN_LENGTH = 40.0            # 每段长度 (m)
TOTAL_LENGTH = BRIDGE_SEGMENTS * SPAN_LENGTH
BEAM_HEIGHT = 2.5             # 梁高 (m), 中性轴到梁底距离
NEUTRAL_AXIS_Y = BEAM_HEIGHT / 2  # 中性轴距离梁底 (m)
YOUNGS_MODULUS = 34.5e9      # 混凝土弹性模量 E (Pa) ~ C40-C50
CROSS_SECTION_AREA = 4.0      # 截面面积 (m²), 简化

# 应力阈值 (Pa)
STRESS_WARNING = 15e6         # 黄色警告阈值 (~15 MPa)
STRESS_DANGER = 25e6          # 红色危险阈值 (~25 MPa)

# 车队模拟参数
TRUCK_WEIGHT_TONS = 50        # 每辆重卡 50 吨
TRUCK_WEIGHT_N = TRUCK_WEIGHT_TONS * 1000 * 9.81  # 牛 (≈ 490.5 kN)
TRUCK_SPACING_M = 25.0        # 车间距 (m)
TRUCK_DEFAULT_SPEED = 15.0    # 默认速度 (m/s, ≈ 54 km/h)
TRUCK_DECAY = 1.2             # 应力在相邻段的衰减系数 (指数衰减)
# 截面惯性矩 I = b·h³/12 (简化矩形截面)
BEAM_INERTIA_I = CROSS_SECTION_AREA * BEAM_HEIGHT ** 2 / 12
# 每辆卡车在跨中引起的应变: ε = (P·L·h) / (8·E·I)
TRUCK_STRAIN_PER_TON = (TRUCK_WEIGHT_N * SPAN_LENGTH * BEAM_HEIGHT) / (8.0 * YOUNGS_MODULUS * BEAM_INERTIA_I)


# ============================================================
# 物理计算模块：基于梁弯曲理论 (Euler-Bernoulli)
# ============================================================
class BeamPhysics:
    """
    将桥梁离散为多个梁单元，基于应变片数据反算挠度和应力。

    核心公式:
        - 应力 σ = E · ε
        - 曲率 κ = ε / y  (y: 到中性轴距离)
        - 梁单元挠度: 由曲率沿梁长积分得到
        - 有限元简化: 每段作为 Timoshenko 梁单元, 用形函数插值

    使用 NumPy 向量化运算, 所有计算经过安全裁剪防止 NaN/inf 溢出。
    """

    # 截面几何参数 (用于有限元矩阵)
    _E = YOUNGS_MODULUS
    _y_n = NEUTRAL_AXIS_Y
    _L = SPAN_LENGTH

    def __init__(self, segments=BRIDGE_SEGMENTS):
        self.segments = segments
        # 全部用 ndarray 保证维度对齐 (shape: (segments,))
        self.strain_data = np.zeros(segments, dtype=np.float64)
        self.deflection = np.zeros(segments, dtype=np.float64)
        self.stress = np.zeros(segments, dtype=np.float64)
        self.curvature = np.zeros(segments, dtype=np.float64)
        # 应变裁剪范围: ±2000 με, 防止传感器异常值导致数值爆炸
        self._strain_clamp = 2000e-6
        # 曲率裁剪范围, 防止除零和极值
        self._curvature_clamp = 5e-3

    def update_strain(self, strains):
        """
        更新应变片读数, 自动对齐维度, 超出部分截断, 不足部分补零。
        使用 np.clip 防止异常值。
        """
        n = min(len(strains), self.segments)
        self.strain_data[:n] = strains[:n]
        if n < self.segments:
            self.strain_data[n:] = 0.0
        # 安全裁剪
        np.clip(self.strain_data, -self._strain_clamp, self._strain_clamp, out=self.strain_data)

    def compute(self):
        """
        基于应变数据, 向量化计算每段的:
        1. 应力 (Pa):   σ = E · ε
        2. 曲率 (1/m):  κ = ε / y_n  (安全除法, y_n 为常量不为零)
        3. 挠度 (m):    由曲率沿梁长累积积分

        所有中间结果经过 np.clip / np.nan_to_num 保证数值稳定。
        """
        # ---- 应力: σ = E · ε  (向量乘法, 维度自动对齐) ----
        np.multiply(self._E, self.strain_data, out=self.stress)
        np.nan_to_num(self.stress, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # ---- 曲率: κ = ε / y_n  (安全除法, y_n 常量 > 0) ----
        np.divide(
            self.strain_data, self._y_n,
            out=self.curvature,
            where=(self._y_n != 0),
        )
        np.nan_to_num(self.curvature, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(self.curvature, -self._curvature_clamp, self._curvature_clamp, out=self.curvature)

        # ---- 挠度: 由曲率沿梁长积分 (向量化累积) ----
        # 每段挠度增量: δ_i = κ_i · L² / 2
        # 使用 np.cumsum 替代手动循环, 保证维度和精度
        delta = 0.5 * self._L ** 2 * self.curvature
        # 保留符号 (正曲率 = 向下弯 = 正挠度)
        np.cumsum(delta, out=self.deflection)
        # 首段强制为 0 (参考点)
        self.deflection[0] = 0.0
        np.nan_to_num(self.deflection, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    def get_status(self):
        """获取所有段的状态数据 (转为 Python list 用于 JSON 序列化)"""
        return {
            "strains": np.round(self.strain_data * 1e6, 2).tolist(),
            "stresses": np.round(self.stress / 1e6, 2).tolist(),
            "deflections": np.round(self.deflection, 4).tolist(),
            "curvatures": np.round(self.curvature, 8).tolist(),
            "thresholds": {
                "warning": STRESS_WARNING / 1e6,
                "danger": STRESS_DANGER / 1e6
            }
        }


# ============================================================
# 模拟传感器数据生成
# ============================================================
class StrainSensorSimulator:
    """
    模拟桥梁各段应变片数据。
    - 基础荷载引起的静态应变
    - 随机车辆通过引起的动态应变
    - 随机异常段 (应力过载) 触发
    """

    def __init__(self, segments=BRIDGE_SEGMENTS):
        self.segments = segments
        self.tick = 0
        # 静态应变: 桥梁自重和恒载 (~50 με)
        self.base_strain = 50e-6
        # 动态应变: 车辆荷载 (0 ~ 200 με)
        self.dynamic_max = 200e-6
        # 标记过载段
        self.overload_segment = -1
        self.overload_duration = 0

    def read(self):
        self.tick += 1
        strains = []

        # 随机触发一段过载
        if self.overload_segment < 0 and random.random() < 0.02:
            self.overload_segment = random.randint(2, self.segments - 3)
            self.overload_duration = random.randint(80, 150)

        for i in range(self.segments):
            # 基础应变 + 正弦波模拟车流
            wave = math.sin(self.tick * 0.05 + i * 0.8) * 30e-6
            # 随机扰动
            noise = (random.random() - 0.5) * 10e-6
            # 叠加
            epsilon = self.base_strain + wave + noise

            # 过载段: 额外应力
            if i == self.overload_segment and self.overload_duration > 0:
                epsilon += 400e-6 + random.random() * 100e-6

            strains.append(epsilon)

        # 倒计时过载
        if self.overload_duration > 0:
            self.overload_duration -= 1
            if self.overload_duration <= 0:
                self.overload_segment = -1

        return strains


# ============================================================
# 车队模拟器：重卡车队沿桥移动，产生动态应力
# ============================================================
class TruckFleetSimulator:
    """
    模拟 N 辆 50 吨重卡以恒定速度通过桥梁。
    - 车辆沿 X 方向 (0 → TOTAL_LENGTH) 匀速移动
    - 每辆车在其所在段产生集中荷载应变
    - 应变通过指数衰减扩散到相邻段 (模拟梁的剪力传递)
    - 可随时启动 / 停止 / 调整车辆数
    """

    def __init__(self, segments=BRIDGE_SEGMENTS):
        self.segments = segments
        self.span = SPAN_LENGTH
        self.total_length = segments * SPAN_LENGTH
        self.trucks = []           # 每辆车: {"pos": m, "speed": m/s}
        self.active = False
        self._strain_contrib = np.zeros(segments, dtype=np.float64)

    def start(self, truck_count, speed=TRUCK_DEFAULT_SPEED):
        """启动车队: 在桥外排队, 依次驶入"""
        self.active = True
        self.trucks = []
        for i in range(truck_count):
            # 初始位置: 依次排在桥入口外, 间距 TRUCK_SPACING_M
            pos = -(i + 1) * TRUCK_SPACING_M
            self.trucks.append({
                "pos": pos,
                "speed": speed,
            })

    def stop(self):
        """停止车队, 清空所有车辆"""
        self.active = False
        self.trucks.clear()
        self._strain_contrib.fill(0.0)

    def tick(self, dt):
        """推进 dt 秒, 更新所有车辆位置"""
        if not self.active:
            self._strain_contrib.fill(0.0)
            return

        for t in self.trucks:
            t["pos"] += t["speed"] * dt

        # 移除已驶离桥梁的车辆
        self.trucks = [t for t in self.trucks if t["pos"] < self.total_length + 20]

        # 如果所有车辆都通过了, 停止模拟
        if len(self.trucks) == 0:
            self.active = False

    def compute_strain(self):
        """
        根据车辆位置计算每段应变量, 返回 ndarray (shape: segments,)。

        物理模型:
        - 集中荷载 P 在简支梁跨中引起的梁底应变: ε_max = (P·L·h) / (8·E·I)
        - 车辆位于段内某位置时, 按距离段中心的比例缩放
        - 应变通过指数衰减传递到相邻段: ε_adj = ε_this * exp(-|Δseg| / decay)
        """
        self._strain_contrib.fill(0.0)

        for t in self.trucks:
            pos = t["pos"]
            if pos < 0 or pos >= self.total_length:
                continue  # 还没上桥或已通过

            # 车辆所在的段索引
            seg_idx = int(pos / self.span)
            if seg_idx >= self.segments:
                continue

            # 车辆在段内的相对位置 (0~1, 0=段左端, 1=段右端)
            local_pos = (pos - seg_idx * self.span) / self.span
            # 距离段中心的距离比例 (0~0.5)
            dist_from_center = abs(local_pos - 0.5)
            # 跨中效应: 在中心时最大, 两端时为 50%
            midspan_factor = 1.0 - 0.5 * (dist_from_center / 0.5)
            # 基础应变
            base_eps = TRUCK_STRAIN_PER_TON * midspan_factor

            # 扩散到所有段
            for j in range(self.segments):
                delta_seg = abs(j - seg_idx)
                decay = math.exp(-delta_seg / TRUCK_DECAY)
                self._strain_contrib[j] += base_eps * decay

        return self._strain_contrib

    def get_truck_positions(self):
        """返回当前在桥上的车辆的归一化位置 (0~1), 用于前端渲染"""
        return [
            max(0.0, min(1.0, t["pos"] / self.total_length))
            for t in self.trucks
            if -5 <= t["pos"] < self.total_length + 5
        ]

    def get_status(self):
        """返回状态字典, 用于 WebSocket 消息"""
        return {
            "active": self.active,
            "count": len(self.trucks),
            "positions": self.get_truck_positions(),
        }


# ============================================================
# WebSocket 服务器
# ============================================================
physics = BeamPhysics()
sensors = StrainSensorSimulator()
fleet = TruckFleetSimulator()

# 当前连接的客户端 (只支持单客户端简化版)
_current_ws = None


async def bridge_monitor(websocket):
    global _current_ws
    _current_ws = websocket
    print("[服务端] 客户端已连接")
    try:
        # 发送初始参数
        init_msg = {
            "type": "init",
            "segments": BRIDGE_SEGMENTS,
            "spanLength": SPAN_LENGTH,
            "totalLength": TOTAL_LENGTH,
            "thresholds": {
                "warning": STRESS_WARNING / 1e6,
                "danger": STRESS_DANGER / 1e6
            }
        }
        await websocket.send(json.dumps(init_msg))
        print("[服务端] 已发送初始化数据")

        # 启动接收任务 (并发处理客户端指令)
        recv_task = asyncio.create_task(_handle_commands(websocket))

        # 持续推送监测数据
        last_tick = asyncio.get_event_loop().time()
        while True:
            now = asyncio.get_event_loop().time()
            dt = now - last_tick
            last_tick = now

            # ---- 读取基础传感器 ----
            base_strains = np.array(sensors.read(), dtype=np.float64)

            # ---- 车队模拟 ----
            fleet.tick(dt)
            fleet_strains = fleet.compute_strain()

            # ---- 叠加: 基础 + 车队 ----
            total_strains = base_strains + fleet_strains

            # ---- 更新物理计算 ----
            physics.update_strain(total_strains)
            physics.compute()

            # ---- 组装状态 ----
            status = physics.get_status()
            status["type"] = "data"
            status["trucks"] = fleet.get_status()   # 附加车队信息

            await websocket.send(json.dumps(status))
            await asyncio.sleep(0.05)  # 20 Hz

    except Exception as e:
        print(f"[服务端] 连接断开: {e}")
    finally:
        recv_task.cancel()
        _current_ws = None


async def _handle_commands(websocket):
    """
    处理来自前端的控制指令:
        {"type": "start_test", "truck_count": N, "speed": m/s}
        {"type": "stop_test"}
    """
    try:
        async for raw in websocket:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            mtype = msg.get("type")
            if mtype == "start_test":
                count = int(msg.get("truck_count", 5))
                speed = float(msg.get("speed", TRUCK_DEFAULT_SPEED))
                count = max(1, min(count, 50))  # 安全范围 1~50
                fleet.start(count, speed)
                print(f"[服务端] 启动车队测试: {count} 辆, {speed} m/s")

            elif mtype == "stop_test":
                fleet.stop()
                print("[服务端] 停止车队测试")

    except Exception as e:
        print(f"[服务端] 指令处理结束: {e}")


async def main():
    print("[服务端] 启动高架桥监测服务 ws://0.0.0.0:8765")
    async with serve(bridge_monitor, "0.0.0.0", 8765):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
