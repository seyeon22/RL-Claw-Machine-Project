from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
import pybullet_data

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")   # 실행 위치와 무관하게 찾도록 절대경로
PANDA_URDF = os.path.join(ASSETS, "franka_panda/panda.urdf")
CUBE_URDF = os.path.join(ASSETS, "cubes/5cm_red_cube.urdf")
CUBE_BASE_SIZE = 0.05  # URDF 상의 큐브 한 변 길이 (m)

DOWN_ORN = p.getQuaternionFromEuler([math.pi, 0, 0])  # 집게가 바닥을 향하는 자세

def get_joint_indices_by_type(pb, body_id: int,
                              include_types=(p.JOINT_REVOLUTE, p.JOINT_PRISMATIC)) -> Tuple[List[int], List[str]]:
    idxs, names = [], []
    for j in range(pb.getNumJoints(body_id)):
        info = pb.getJointInfo(body_id, j)
        if info[2] in include_types:
            idxs.append(j)
            names.append(info[1].decode("utf-8"))
    return idxs, names


def get_joint_index_by_name(pb, body_id: int, name: str) -> int:
    for j in range(pb.getNumJoints(body_id)):
        if pb.getJointInfo(body_id, j)[1].decode("utf-8") == name:
            return j
    raise ValueError(f"Joint '{name}' not found.")


def get_link_index_by_name(pb, body_id: int, name: str) -> int:
    for j in range(pb.getNumJoints(body_id)):
        if pb.getJointInfo(body_id, j)[12].decode("utf-8") == name:
            return j
    raise ValueError(f"Link '{name}' not found.")


def read_limits(pb, body_id: int, joint_indices: List[int]):
    lowers, uppers, ranges = [], [], []
    for j in joint_indices:
        info = pb.getJointInfo(body_id, j)
        lowers.append(info[8])
        uppers.append(info[9])
        ranges.append(info[9] - info[8])
    return lowers, uppers, ranges


def open_gripper(pb, body_id: int, j1: int, j2: int, width_each=0.04, force=50.0):
    for j in (j1, j2):
        pb.setJointMotorControl2(body_id, j, p.POSITION_CONTROL, targetPosition=width_each,
                                 positionGain=0.01, velocityGain=0.1, force=force)


def close_gripper(pb, body_id: int, j1: int, j2: int, force=50.0):
    for j in (j1, j2):
        pb.setJointMotorControl2(body_id, j, p.POSITION_CONTROL, targetPosition=0.0,
                                 positionGain=0.01, velocityGain=0.1, force=force)


def object_has_settled(pb, body_id: int, lin_thresh=0.03, ang_thresh=0.1) -> bool:
    lin, ang = pb.getBaseVelocity(body_id)
    return (np.linalg.norm(lin) < lin_thresh) and (np.linalg.norm(ang) < ang_thresh)


def smooth_joint_targets(pb, body_id: int, joint_indices: List[int], ik_targets: Sequence[float],
                         step_size=0.02) -> List[float]:
    out = []
    for k, j in enumerate(joint_indices):
        curr = pb.getJointState(body_id, j)[0]
        delta = float(ik_targets[k]) - curr
        out.append(curr + float(np.clip(delta, -step_size, step_size)))
    return out


def yaw_aligned_down_orn(yaw: float) -> Tuple[float, ...]:
    qz = p.getQuaternionFromEuler([0, 0, yaw])
    _, q = p.multiplyTransforms([0, 0, 0], qz, [0, 0, 0], DOWN_ORN)
    return q


def cube_grasp_yaw(orn) -> float:
    yaw = p.getEulerFromQuaternion(orn)[2]
    return (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4


# 인형뽑기 씬
@dataclass
class ObjectSpec:
    body_id: int
    size: float          # 큐브: 한 변 길이, 구: 지름 [m]
    mass: float          # [kg]
    friction: float      # lateral friction
    init_pos: np.ndarray
    color: Tuple[float, float, float, float]
    shape: str = "cube"


@dataclass
class SceneConfig:
    # 물체가 놓이는 영역 (로봇 앞쪽)
    pick_x: Tuple[float, float] = (0.36, 0.64)
    pick_y: Tuple[float, float] = (-0.34, 0.04)
    min_separation: float = 0.13      # 물체 중심 간 최소 거리 (집게 손가락이 이웃 물체를 치지 않도록)
    # 물체 특성 범위
    size_range: Tuple[float, float] = (0.04, 0.06)
    mass_range: Tuple[float, float] = (0.05, 0.60)
    friction_range: Tuple[float, float] = (0.25, 1.0)
    shape: str = "cube"               # "cube" | "sphere" | "mixed"
    rolling_friction: float = 0.002   # 구가 바닥에서 끝없이 굴러가지 않도록
    # 획득 구역 (인형뽑기 배출구 역할을 하는 상자)
    bin_center: Tuple[float, float] = (0.45, 0.33)
    bin_inner: float = 0.18           # 안쪽 한 변
    bin_wall_h: float = 0.06
    bin_wall_t: float = 0.01


# 천장 집게용: 물체 6~10개가 들어가도록 집기 영역과 획득 상자를 넓힘
GANTRY_SCENE = SceneConfig(
    pick_x=(0.28, 0.72),        # 유리벽(x=0.15/0.85)과 벌린 발이 닿지 않는 범위
    pick_y=(-0.40, 0.10),
    min_separation=0.12,
    bin_center=(0.50, 0.35),
    bin_inner=0.26,
)

PALETTE = [
    (0.95, 0.35, 0.45, 1), (0.30, 0.65, 0.95, 1), (0.98, 0.80, 0.25, 1),
    (0.55, 0.85, 0.45, 1), (0.75, 0.50, 0.95, 1), (0.98, 0.55, 0.20, 1),
    (0.30, 0.85, 0.85, 1), (0.95, 0.55, 0.80, 1), (0.60, 0.45, 0.30, 1), (0.85, 0.85, 0.85, 1),
]


def setup_world(pb, gravity=-10.0, dt=1. / 240.):
    pb.setAdditionalSearchPath(pybullet_data.getDataPath())
    pb.setGravity(0, 0, gravity)
    pb.setTimeStep(dt)
    plane = pb.loadURDF("plane.urdf")
    return plane


def build_bin(pb, cfg: SceneConfig) -> List[int]:
    # 얇은 벽 4개로 된 상자. 물체를 여기에 넣으면 획득 성공.
    cx, cy = cfg.bin_center
    half_in, t, h = cfg.bin_inner / 2, cfg.bin_wall_t, cfg.bin_wall_h
    color = [0.15, 0.85, 0.35, 1]
    walls = []
    specs = [  # (offset_x, offset_y, half_extent_x, half_extent_y)
        (half_in + t / 2, 0, t / 2, half_in + t),
        (-half_in - t / 2, 0, t / 2, half_in + t),
        (0, half_in + t / 2, half_in + t, t / 2),
        (0, -half_in - t / 2, half_in + t, t / 2),
    ]
    for ox, oy, hx, hy in specs:
        col = pb.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, h / 2])
        vis = pb.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, h / 2], rgbaColor=color)
        walls.append(pb.createMultiBody(0, col, vis, [cx + ox, cy + oy, h / 2]))
    # 바닥 표시 (시각 전용)
    vis = pb.createVisualShape(p.GEOM_BOX, halfExtents=[half_in, half_in, 0.001], rgbaColor=[0.6, 1.0, 0.6, 0.6])
    walls.append(pb.createMultiBody(0, -1, vis, [cx, cy, 0.001]))
    return walls


def sample_positions(rng: np.random.Generator, n: int, cfg: SceneConfig,
                     max_restarts=200, tries_per_layout=300) -> List[np.ndarray]:
    for _ in range(max_restarts):
        pts: List[np.ndarray] = []
        for _ in range(tries_per_layout):
            cand = np.array([rng.uniform(*cfg.pick_x), rng.uniform(*cfg.pick_y)])
            if all(np.linalg.norm(cand - q) >= cfg.min_separation for q in pts):
                pts.append(cand)
                if len(pts) == n:
                    return pts
    raise RuntimeError(f"{n}개 물체를 겹치지 않게 배치하지 못했습니다. pick 영역/간격을 조정하세요.")


def spawn_objects(pb, rng: np.random.Generator, n: int, cfg: SceneConfig,
                  random_yaw=True) -> List[ObjectSpec]:
    objs = []
    for i, xy in enumerate(sample_positions(rng, n, cfg)):
        size = float(rng.uniform(*cfg.size_range))
        mass = float(rng.uniform(*cfg.mass_range))
        fric = float(rng.uniform(*cfg.friction_range))
        shape = cfg.shape if cfg.shape != "mixed" else ("sphere" if rng.random() < 0.5 else "cube")
        yaw = float(rng.uniform(-math.pi / 4, math.pi / 4)) if random_yaw else 0.0
        pos = [float(xy[0]), float(xy[1]), size / 2 + 0.002]
        color = PALETTE[i % len(PALETTE)]
        if shape == "sphere":
            col = pb.createCollisionShape(p.GEOM_SPHERE, radius=size / 2)
            vis = pb.createVisualShape(p.GEOM_SPHERE, radius=size / 2, rgbaColor=color)
            body = pb.createMultiBody(mass, col, vis, pos)
            pb.changeDynamics(body, -1, lateralFriction=fric, spinningFriction=0.001,
                              rollingFriction=cfg.rolling_friction, restitution=0.1)
        else:
            body = pb.loadURDF(CUBE_URDF, pos, p.getQuaternionFromEuler([0, 0, yaw]),
                               globalScaling=size / CUBE_BASE_SIZE)
            pb.changeDynamics(body, -1, mass=mass, lateralFriction=fric,
                              spinningFriction=0.001, rollingFriction=0.0001)
            pb.changeVisualShape(body, -1, rgbaColor=color)
        objs.append(ObjectSpec(body, size, mass, fric, np.array(pos), color, shape))
    return objs


# 힘 / 속도 제어기
class ClawController:
    def __init__(self, pb, dt=1. / 240., arm_torque=200.0, pos_gain=0.2, vel_gain=1.0,
                 max_joint_step=0.03, open_force=50.0):
        self.pb = pb
        self.dt = dt
        self.arm_torque = arm_torque
        self.pos_gain = pos_gain
        self.vel_gain = vel_gain
        self.max_joint_step = max_joint_step
        self.open_force = open_force

        self.panda = pb.loadURDF(PANDA_URDF, [0, 0, 0], useFixedBase=True)
        self.body = self.panda
        self.n_fingers = 2
        # 경로 파라미터 (005 와 동일한 의미; 손(panda_hand) 기준 높이)
        self.travel_z = 0.30
        self.grasp_clearance = 0.10   # 물체 중심 + 0.10 = 파지 시 손 높이
        self.release_z = 0.21
        self.home = np.array([0.45, 0.0, self.travel_z])
        self.joints, _ = get_joint_indices_by_type(pb, self.panda)        # 7 arm + 2 finger
        self.arm_joints = self.joints[:7]
        self.j_f1 = get_joint_index_by_name(pb, self.panda, "panda_finger_joint1")
        self.j_f2 = get_joint_index_by_name(pb, self.panda, "panda_finger_joint2")
        self.eef = get_link_index_by_name(pb, self.panda, "panda_hand")
        self.grasp_link = get_link_index_by_name(pb, self.panda, "panda_grasptarget")
        self.finger_links = (self.j_f1, self.j_f2)  # finger joint index == finger link index
        self.lowers, self.uppers, self.ranges = read_limits(pb, self.panda, self.joints)
        for j in self.joints:  # 기본 모터 해제 (005 와 동일)
            pb.setJointMotorControl2(self.panda, j, p.VELOCITY_CONTROL, force=0.0)

        self.rest_pose: Optional[List[float]] = None
        self.cmd_pos = np.zeros(3)
        self.cmd_at_target = False
        self.gripper_closed = False
        self.grip_force_cmd = 0.0

    # reset
    def reset_to(self, home_pos: Sequence[float], orn=DOWN_ORN):
        pb = self.pb
        neutral = [lo + 0.5 * ra for lo, ra in zip(self.lowers, self.ranges)]
        neutral[3] = -2.0   # 팔꿈치 접기
        neutral[5] = 2.0
        neutral[7] = neutral[8] = 0.04
        for k, j in enumerate(self.joints):
            pb.resetJointState(self.panda, j, neutral[k])
        for _ in range(30):  # IK 반복으로 정확도 향상
            ik = pb.calculateInverseKinematics(self.panda, self.eef, home_pos, orn,
                                               lowerLimits=self.lowers, upperLimits=self.uppers,
                                               jointRanges=self.ranges, restPoses=neutral)
            for k, j in enumerate(self.arm_joints):
                pb.resetJointState(self.panda, j, ik[k])
        self.rest_pose = [pb.getJointState(self.panda, j)[0] for j in self.joints]
        pb.resetJointState(self.panda, self.j_f1, 0.04)
        pb.resetJointState(self.panda, self.j_f2, 0.04)
        self.cmd_pos = self.hand_pos()
        self._hold_arm(self.rest_pose[:7])
        self.release()

    # actuation
    def _hold_arm(self, targets):
        for k, j in enumerate(self.arm_joints):
            self.pb.setJointMotorControl2(self.panda, j, p.POSITION_CONTROL, targetPosition=targets[k],
                                          positionGain=self.pos_gain, velocityGain=self.vel_gain,
                                          force=self.arm_torque)

    def move_step(self, waypoint: Sequence[float], yaw: float, speed: float, tol=0.01) -> bool:
        pb = self.pb
        orn = yaw_aligned_down_orn(yaw)
        wp = np.asarray(waypoint, dtype=float)
        d = wp - self.cmd_pos
        dist = float(np.linalg.norm(d))
        step = max(speed, 0.0) * self.dt
        self.cmd_pos = wp.copy() if dist <= step else self.cmd_pos + d / dist * step
        self.cmd_at_target = dist <= step   # 명령점은 도착 (실제 손은 아직일 수 있음)

        ik = pb.calculateInverseKinematics(self.panda, self.eef, self.cmd_pos.tolist(), orn,
                                           lowerLimits=self.lowers, upperLimits=self.uppers,
                                           jointRanges=self.ranges, restPoses=self.rest_pose,
                                           maxNumIterations=20)
        targets = smooth_joint_targets(pb, self.panda, self.arm_joints, ik[:7], step_size=self.max_joint_step)
        self._hold_arm(targets)
        return dist <= step and np.linalg.norm(self.hand_pos() - wp) < tol

    def hold_position(self, yaw: float):
        # 현재 명령 위치 유지 (집게를 닫거나 열 때)
        self.move_step(self.cmd_pos, yaw, 0.0)

    def grip(self, force: float):
        self.gripper_closed = True
        self.grip_force_cmd = float(force)
        close_gripper(self.pb, self.panda, self.j_f1, self.j_f2, force=force)

    def release(self):
        self.gripper_closed = False
        self.grip_force_cmd = 0.0
        open_gripper(self.pb, self.panda, self.j_f1, self.j_f2, width_each=0.04, force=self.open_force)

    # sensing
    def hand_pos(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.panda, self.eef)[4])

    def hand_vel(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.panda, self.eef, computeLinkVelocity=1)[6])

    def grasp_center(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.panda, self.grasp_link)[4])

    def finger_width(self) -> float:
        return self.pb.getJointState(self.panda, self.j_f1)[0] + self.pb.getJointState(self.panda, self.j_f2)[0]

    def opening(self) -> float:
        # 집게 벌림 정도 (0 = 완전히 닫힘, 1 = 완전히 열림)
        return self.finger_width() / 0.08

    def finger_speed(self) -> float:
        return abs(self.pb.getJointState(self.panda, self.j_f1)[1]) + abs(self.pb.getJointState(self.panda, self.j_f2)[1])

    def finger_contacts(self, body_id: int) -> Tuple[bool, bool, float]:
        flags, total = [], 0.0
        for link in self.finger_links:
            cps = self.pb.getContactPoints(bodyA=self.panda, bodyB=body_id, linkIndexA=link)
            flags.append(len(cps) > 0)
            total += sum(c[9] for c in cps)
        return flags[0], flags[1], total / 2.0


CLAW_URDF = os.path.join(ASSETS, "claw_machine/claw_gantry.urdf")


@dataclass
class CabinetConfig:
    ceiling_h: float = 0.80                     # 갠트리 레일 높이
    x_range: Tuple[float, float] = (0.15, 0.85)  # 유리벽(충돌 O) 위치 = 물리적 경계. 관절 한계 x 0.20~0.80 + 5cm
    y_range: Tuple[float, float] = (-0.50, 0.52)  #                                      y -0.45~0.47 + 5cm
    glass: bool = True


@dataclass
class CabinetVisual:
    x_range: Optional[Tuple[float, float]] = (0.25, 0.75)   # 보이는 프레임 안쪽 크기 [m]
    y_range: Optional[Tuple[float, float]] = (-0.40, 0.50)
    pillar: float = 0.015                                   # 기둥 반두께 [m]
    roof_t: float = 0.010                                   # 지붕 반두께 [m]
    frame_rgba: Tuple[float, ...] = (0.78, 0.16, 0.24, 1)   # 기둥
    roof_rgba: Tuple[float, ...] = (0.93, 0.90, 0.92, 1)
    rail_rgba: Tuple[float, ...] = (0.30, 0.30, 0.35, 1)
    floor_rgba: Tuple[float, ...] = (0.68, 0.71, 0.77, 1)   # 바닥판: 파스텔색 물체가 잘 보이도록 차가운 회색
    glass_rgba: Tuple[float, ...] = (0.70, 0.85, 1.00, 0.10)

    def ranges(self, cab: CabinetConfig):
        return tuple(self.x_range or cab.x_range), tuple(self.y_range or cab.y_range)


def build_cabinet(pb, cab: CabinetConfig, visual: Optional[CabinetVisual] = None) -> List[int]:
    vs = visual or CabinetVisual()
    x0, x1 = cab.x_range
    y0, y1 = cab.y_range
    H = cab.ceiling_h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    (vx0, vx1), (vy0, vy1) = vs.ranges(cab)          # 보이는 프레임
    vcx, vcy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
    vhx, vhy = (vx1 - vx0) / 2, (vy1 - vy0) / 2
    bodies = []

    def box(half, pos, collide, vis_half, vis_pos, rgba):
        col = pb.createCollisionShape(p.GEOM_BOX, halfExtents=half) if collide else -1
        vis = pb.createVisualShape(p.GEOM_BOX, halfExtents=vis_half, rgbaColor=list(rgba),
                                   visualFramePosition=(np.asarray(vis_pos, float) - np.asarray(pos, float)).tolist())
        bodies.append(pb.createMultiBody(0, col, vis, pos))

    t, vt = 0.02, vs.pillar
    top = H + 0.10                   # 전체 높이는 그대로
    for (x, vx) in ((x0 - t, vx0 - vt), (x1 + t, vx1 + vt)):      # 기둥 (충돌 O: 물리 경계 모서리 / 보이는 것: 외관 프레임 모서리)
        for (y, vy) in ((y0 - t, vy0 - vt), (y1 + t, vy1 + vt)):
            box([t, t, top / 2], [x, y, top / 2], True, [vt, vt, top / 2], [vx, vy, top / 2], vs.frame_rgba)
    box(None, [cx, cy, top + 0.015], False,                                                     # 지붕
        [vhx + 2 * vt, vhy + 2 * vt, vs.roof_t], [vcx, vcy, top + vs.roof_t], vs.roof_rgba)
    for (y, vy) in ((y0 + 0.01, vy0 + 0.01), (y1 - 0.01, vy1 - 0.01)):                         # X 레일 (브리지가 이 위를 달림)
        box(None, [cx, y, H + 0.045], False, [vhx, 0.012, 0.012], [vcx, vy, H + 0.045], vs.rail_rgba)
    box(None, [cx, cy, 0.01], False,                                                            # 바닥판 (윗면 = 바닥 높이, 물체가 묻혀 보이지 않게)
        [vhx + 2 * vt, vhy + 2 * vt, 0.01], [vcx, vcy, 0.0008 - 0.01], vs.floor_rgba)
    if cab.glass:                                                                               # 유리벽 (충돌 O: 물리 경계 / 보이는 것: 외관 프레임)
        for pos, half, vpos, vhalf in (([x0, cy, H / 2], [0.003, hy, H / 2], [vx0, vcy, H / 2], [0.003, vhy, H / 2]),
                                       ([x1, cy, H / 2], [0.003, hy, H / 2], [vx1, vcy, H / 2], [0.003, vhy, H / 2]),
                                       ([cx, y0, H / 2], [hx, 0.003, H / 2], [vcx, vy0, H / 2], [vhx, 0.003, H / 2]),
                                       ([cx, y1, H / 2], [hx, 0.003, H / 2], [vcx, vy1, H / 2], [vhx, 0.003, H / 2])):
            box(half, pos, True, vhalf, vpos, vs.glass_rgba)
    return bodies


def gantry_urdf(cab: CabinetConfig, visual: Optional[CabinetVisual] = None) -> str:
    (_, _), (vy0, vy1) = (visual or CabinetVisual()).ranges(cab)
    length, c = (vy1 - vy0) - 0.04, (vy0 + vy1) / 2          # 원본: 레일 y -0.49 / 0.51 사이, 길이 0.98, 중심 0.01
    if abs(length - 0.98) < 1e-9 and abs(c - 0.01) < 1e-9:
        return CLAW_URDF
    with open(CLAW_URDF) as f:
        src = f.read()
    old = '<origin xyz="0 0.01 0.02" rpy="0 0 0"/>\n      <geometry><box size="0.04 0.98 0.025"/></geometry>'
    assert src.count(old) == 1, "claw_gantry.urdf 의 브리지 visual 이 바뀌었습니다"
    new = f'<origin xyz="0 {c:.4f} 0.02" rpy="0 0 0"/>\n      <geometry><box size="0.04 {length:.4f} 0.025"/></geometry>'
    out = src.replace(old, new)
    path = os.path.join(tempfile.gettempdir(), f"claw_gantry_bridge_{c:.4f}_{length:.4f}.urdf")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(out)
        os.replace(tmp, path)
    return path


class GantryClaw:
    # 천장 레일에 매달려 위에서 내려오는 인형뽑기 집게

    def __init__(self, pb, dt=1. / 240., cabinet: Optional[CabinetConfig] = None,
                 gantry_force=400.0, pos_gain=0.3, vel_gain=1.0, open_force=3.0,
                 visual: Optional[CabinetVisual] = None):
        self.pb = pb
        self.dt = dt
        self.cab = cabinet or CabinetConfig()
        self.gantry_force = gantry_force
        self.pos_gain = pos_gain
        self.vel_gain = vel_gain
        self.open_torque = open_force
        H = self.cab.ceiling_h

        self.body = pb.loadURDF(gantry_urdf(self.cab, visual), [0, 0, H], useFixedBase=True)   # 브리지 표시 길이만 외관에 맞춤
        self.jx = get_joint_index_by_name(pb, self.body, "gantry_x")
        self.jy = get_joint_index_by_name(pb, self.body, "gantry_y")
        self.jz = get_joint_index_by_name(pb, self.body, "gantry_z")
        self.jyaw = get_joint_index_by_name(pb, self.body, "claw_yaw")
        self.prongs = [get_joint_index_by_name(pb, self.body, f"prong_joint_{k}") for k in range(4)]
        self.head = get_link_index_by_name(pb, self.body, "claw_head")
        self.grasp_link = get_link_index_by_name(pb, self.body, "grasp_point")
        self.carriage = get_link_index_by_name(pb, self.body, "y_carriage")
        for j in range(pb.getNumJoints(self.body)):
            pb.setJointMotorControl2(self.body, j, p.VELOCITY_CONTROL, force=0.0)
        self.z_lo, self.z_hi = pb.getJointInfo(self.body, self.jz)[8:10]
        self.prong_open, self.prong_close = 0.32, -0.50   # 벌림 각도: 이웃 물체를 치지 않도록 작게
        self.lever = 0.095   # 발 회전축 ~ 접촉점 거리 [m]

        self.n_fingers = 4
        # 경로 파라미터 (집게 머리(claw_head) 기준 높이)
        self.travel_z = 0.42          # 이동 높이: 발 끝이 물체/상자 벽보다 충분히 위
        self.grasp_clearance = 0.12   # 물체 중심 + 0.12 = 파지 시 머리 높이 (발 끝 ~= 물체 중심 약간 아래)
        self.release_z = 0.25
        self.home = np.array([0.50, -0.10, self.travel_z])

        self.cmd_pos = np.zeros(3)
        self.cmd_yaw = 0.0
        self.cmd_at_target = False
        self.gripper_closed = False
        self.grip_force_cmd = 0.0

    # helpers
    def _joint_targets(self, pos, yaw):
        H = self.cab.ceiling_h
        tz = float(np.clip(pos[2] - H, self.z_lo, self.z_hi))
        for j, tgt in ((self.jx, pos[0]), (self.jy, pos[1]), (self.jz, tz)):
            self.pb.setJointMotorControl2(self.body, j, p.POSITION_CONTROL, targetPosition=float(tgt),
                                          positionGain=self.pos_gain, velocityGain=self.vel_gain,
                                          force=self.gantry_force)
        self.pb.setJointMotorControl2(self.body, self.jyaw, p.POSITION_CONTROL, targetPosition=float(yaw),
                                      positionGain=0.3, velocityGain=1.0, force=20.0)

    def _set_prongs(self, target, torque):
        for j in self.prongs:
            self.pb.setJointMotorControl2(self.body, j, p.POSITION_CONTROL, targetPosition=target,
                                          positionGain=0.05, velocityGain=0.5, force=torque)

    # reset
    def reset_to(self, home_pos: Sequence[float]):
        pb, H = self.pb, self.cab.ceiling_h
        for j, v in ((self.jx, home_pos[0]), (self.jy, home_pos[1]), (self.jz, home_pos[2] - H), (self.jyaw, 0.0)):
            pb.resetJointState(self.body, j, v)
        for j in self.prongs:
            pb.resetJointState(self.body, j, self.prong_open)
        self.cmd_pos = np.array(home_pos, dtype=float)
        self.cmd_yaw = 0.0
        self._joint_targets(self.cmd_pos, 0.0)
        self.release()

    # actuation
    def move_step(self, waypoint: Sequence[float], yaw: float, speed: float, tol=0.01) -> bool:
        wp = np.asarray(waypoint, dtype=float)
        d = wp - self.cmd_pos
        dist = float(np.linalg.norm(d))
        step = max(speed, 0.0) * self.dt
        self.cmd_pos = wp.copy() if dist <= step else self.cmd_pos + d / dist * step
        self.cmd_at_target = dist <= step
        self.cmd_yaw = float(yaw)
        self._joint_targets(self.cmd_pos, self.cmd_yaw)
        return dist <= step and np.linalg.norm(self.hand_pos() - wp) < tol

    def hold_position(self, yaw: float):
        self.move_step(self.cmd_pos, yaw, 0.0)

    def grip(self, force: float):
        self.gripper_closed = True
        self.grip_force_cmd = float(force)
        self._set_prongs(self.prong_close, force * self.lever)

    def release(self):
        self.gripper_closed = False
        self.grip_force_cmd = 0.0
        self._set_prongs(self.prong_open, self.open_torque)

    # sensing
    def hand_pos(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.body, self.head)[4])

    def hand_vel(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.body, self.head, computeLinkVelocity=1)[6])

    def carriage_pos(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.body, self.carriage)[4])

    def grasp_center(self) -> np.ndarray:
        return np.array(self.pb.getLinkState(self.body, self.grasp_link)[4])

    def opening(self) -> float:
        a = np.mean([self.pb.getJointState(self.body, j)[0] for j in self.prongs])
        return float((a - self.prong_close) / (self.prong_open - self.prong_close))

    def finger_speed(self) -> float:
        return float(sum(abs(self.pb.getJointState(self.body, j)[1]) for j in self.prongs) * self.lever)

    def finger_contacts(self, body_id: int) -> Tuple[bool, bool, float]:
        hits, total = [], 0.0
        for j in self.prongs:
            cps = self.pb.getContactPoints(bodyA=self.body, bodyB=body_id, linkIndexA=j)
            hits.append(len(cps) > 0)
            total += sum(c[9] for c in cps)
        return (hits[0] or hits[2]), (hits[1] or hits[3]), total / self.n_fingers


class AccelLimitedGantry(GantryClaw):
    max_accel = 2.0

    def reset_to(self, home_pos):
        super().reset_to(home_pos)
        self.cmd_vel = np.zeros(3)

    def move_step(self, waypoint, yaw, speed, tol=0.01) -> bool:
        wp = np.asarray(waypoint, dtype=float)
        if not hasattr(self, "cmd_vel"):
            self.cmd_vel = np.zeros(3)
        a, dt = self.max_accel, self.dt
        d = wp - self.cmd_pos
        dist = float(np.linalg.norm(d))
        if dist > 1e-9:
            # 남은 거리에서 a 로 멈출 수 있는 속도 이하로 (도착 시 감속)
            v_des = d / dist * min(max(speed, 0.0), math.sqrt(2.0 * a * dist))
        else:
            v_des = np.zeros(3)
        dv = v_des - self.cmd_vel
        n = float(np.linalg.norm(dv))
        if n > a * dt:
            dv *= a * dt / n
        self.cmd_vel = self.cmd_vel + dv
        step = self.cmd_vel * dt
        arrived = dist <= max(float(np.dot(step, d / dist)) if dist > 1e-9 else 0.0, 1e-4)
        if arrived:
            self.cmd_pos = wp.copy()
            self.cmd_vel = np.zeros(3)
        else:
            self.cmd_pos = self.cmd_pos + step
        self.cmd_at_target = arrived
        self.cmd_yaw = float(yaw)
        self._joint_targets(self.cmd_pos, self.cmd_yaw)
        return arrived and np.linalg.norm(self.hand_pos() - wp) < tol
