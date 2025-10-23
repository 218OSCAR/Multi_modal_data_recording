#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS1 Data Recorder (Darko: RBKairos + Franka + Gripper + RealSense + Kinect)
[Python 3] - 10 Hz 聚合 + slop - episode stop 时保存为 .npz（原子写入，写后校验）
"""

import os
import sys
import json
import time
import uuid
import threading
import collections
import traceback
import zipfile

import numpy as np
import rospy
from std_srvs.srv import Trigger, TriggerResponse
from sensor_msgs.msg import JointState, Image, CompressedImage
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
from franka_msgs.msg import FrankaState
from geometry_msgs.msg import WrenchStamped
import cv2
import glob, re


import queue  # Python 3

# ------------------------ Utils ------------------------



def t_now():
    return rospy.get_rostime().to_sec()

def t_from_stamp(stamp):
    try:
        return stamp.to_sec()
    except Exception:
        try:
            return float(stamp.secs) + float(stamp.nsecs) * 1e-9
        except Exception:
            return None

def safe_stack(arr_list, axis=0):
    """形状一致 -> stack；不一致 -> dtype=object 的 array（npz 可保存，读取需 allow_pickle=True）"""
    if len(arr_list) == 0:
        return np.array([])
    first_shape = np.shape(arr_list[0])
    same = all(np.shape(a) == first_shape for a in arr_list)
    if same:
        return np.stack(arr_list, axis=axis)
    else:
        return np.array(arr_list, dtype=object)

# def list_to_object_array(lst):
#     """把一个任意类型的列表（如图片帧、点云帧等）转换成一个 numpy 的对象数组"""
#     return np.array(lst, dtype=object)
def list_to_object_array(lst):
    arr = np.empty((len(lst),), dtype=object)
    arr[:] = lst
    return arr

# ------------------------ Base Worker ------------------------

class RecorderWorker(object):
    """订阅一个 topic，缓存 (t, data)"""
    def __init__(self, topic, msg_type, parse_fn, maxlen=1000, name='worker'):
        self.topic = topic
        self.msg_type = msg_type
        self.parse_fn = parse_fn
        self.name = name
        self.buf = collections.deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.sub = rospy.Subscriber(topic, msg_type, self._cb, queue_size=10)
        self.count = 0

    def _cb(self, msg):
        t = t_from_stamp(getattr(msg, 'header', None).stamp) if hasattr(msg, 'header') else None
        if t is None:
            t = t_now()
        try:
            data = self.parse_fn(msg)
            with self.lock:
                self.buf.append((t, data))
                self.count += 1
        except Exception as e:
            rospy.logwarn("[%s] parse error: %s\n%s", self.name, e, traceback.format_exc())

    def nearest(self, t_star, max_slop):
        """从 buf 中找与 t_star 时间最接近且 |dt|<=max_slop 的项"""
        with self.lock:
            if not self.buf:
                return None
            best = None
            best_dt = 1e9
            for (t, d) in self.buf:
                dt = abs(t - t_star)
                if dt < best_dt:
                    best = (t, d); best_dt = dt
            if best_dt <= max_slop:
                return best
            return None

# ------------------------ Specific Workers ------------------------


class FTRecorder(RecorderWorker):
    """/inertial_wrench_compensation/wrench_compensated -> [Fx, Fy, Fz, Tx, Ty, Tz]"""
    def __init__(self, topic='/inertial_wrench_compensation/wrench_compensated', maxlen=2000):
        def parse_wrench(msg):
            f = msg.wrench.force
            t = msg.wrench.torque
            return np.asarray([f.x, f.y, f.z, t.x, t.y, t.z], dtype=np.float32)
        super(FTRecorder, self).__init__(topic, WrenchStamped, parse_wrench, maxlen=maxlen, name='FT')

class FrankaArmRecorder(RecorderWorker):
    """Franka /joint_states -> q[7]"""
    def __init__(self, topic='/franka/joint_states', joint_names=None):
        self.joint_names = joint_names
        def parse_js(msg):
            if self.joint_names and msg.name:
                name_to_pos = dict(zip(msg.name, msg.position))
                qs = [name_to_pos.get(n, 0.0) for n in self.joint_names]
            else:
                qs = list(msg.position[:7])
                if len(qs) < 7:
                    qs = qs + [0.0]*(7-len(qs))
            return np.asarray(qs, dtype=np.float32)
        super(FrankaArmRecorder, self).__init__(topic, JointState, parse_js, maxlen=1000, name='FrankaArm')

class FrankaEERecorder(RecorderWorker):
    """Franka /franka_state_controller/franka_states -> pos(3), R[:,0:2].flatten(6)"""
    def __init__(self, topic='/franka_state_controller/franka_states'):
        def parse_fs(msg):
            T = np.asarray(msg.O_T_EE, dtype=np.float64).reshape(4, 4, order='F')
            pos = T[:3, 3]
            R = T[:3, :3]
            R_cols = R[:, :2].reshape(-1)
            return np.concatenate([pos, R_cols], axis=0)  # (9,)
        super(FrankaEERecorder, self).__init__(topic, FrankaState, parse_fn=parse_fs, maxlen=1000, name='FrankaEE')

class GripperRecorder(RecorderWorker):
    """Gripper joint_states -> [binary(1=close/0=open), width]"""
    def __init__(self, topic='/franka_gripper/joint_states', close_threshold=0.078):
        self.close_threshold = float(close_threshold)
        def parse_grip(msg):
            width = None
            if 'panda_finger_joint1' in msg.name and 'panda_finger_joint2' in msg.name:
                j1 = msg.name.index('panda_finger_joint1')
                j2 = msg.name.index('panda_finger_joint2')
                width = float(msg.position[j1] + msg.position[j2])
            elif len(msg.position) > 0:
                width = float(msg.position[0])
            else:
                width = 0.0
            state = 0 if width < self.close_threshold else 1
            return np.asarray([state, width], dtype=np.float32)
        super(GripperRecorder, self).__init__(topic, JointState, parse_grip, maxlen=1000, name='Gripper')

class BaseRecorder(RecorderWorker):
    """/odom -> vx, vy, yaw_rate"""
    def __init__(self, topic='/odom'):
        def parse_odom(msg):
            vx = msg.twist.twist.linear.x
            vy = msg.twist.twist.linear.y
            wz = msg.twist.twist.angular.z
            return np.asarray([vx, vy, wz], dtype=np.float32)
        super(BaseRecorder, self).__init__(topic, Odometry, parse_odom, maxlen=1000, name='Base')

# >>> NEW/UPDATED: 机器人底座位姿（position + quaternion）
class BasePoseRecorder(RecorderWorker):
    """/odom -> position(x,y,z) + orientation(quaternion x,y,z,w)"""
    def __init__(self, topic='/odom'):
        def parse_pose(msg):
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            pos = np.asarray([p.x, p.y, p.z], dtype=np.float32)
            quat = np.asarray([q.x, q.y, q.z, q.w], dtype=np.float32)
            return np.concatenate([pos, quat], axis=0)  # (7,)
        super(BasePoseRecorder, self).__init__(topic, Odometry, parse_pose, maxlen=1000, name='BasePose')

    
# ---------- Tactile Image (e.g., GelSight) ----------

class TactileRecorder(object):
    """Single image buffer + nearest-neighbor alignment (e.g., GelSight)"""
    def __init__(self, topic='/gelsight/image_raw', name='Tactile',
                 maxlen=300, bgr_to_rgb=True,
                 img_stamp_mode='auto', max_stamp_skew=1.0):
        self.name = name
        self.bridge = CvBridge()
        self.bgr_to_rgb = bgr_to_rgb
        self.buf = collections.deque(maxlen=maxlen)
        self.lock = threading.Lock()
        self.count = 0

        self.img_stamp_mode = str(img_stamp_mode).lower()
        self.max_stamp_skew = float(max_stamp_skew)
        self._warned_skew = False

        # 仅支持非压缩 Image（/gelsight/image_raw）
        self.sub = rospy.Subscriber(topic, Image, self._cb, queue_size=10)

    def _pick_ts(self, msg):
        now = t_now()
        if self.img_stamp_mode == 'now':
            return now
        tmsg = None
        if hasattr(msg, 'header'):
            tmsg = t_from_stamp(msg.header.stamp)
        if tmsg is None:
            return now
        if self.img_stamp_mode == 'msg':
            return tmsg
        if abs(tmsg - now) > self.max_stamp_skew:
            if not self._warned_skew:
                rospy.logwarn("[%s] image stamp skew %.3fs > %.3fs, fallback to wall-time (once).",
                              self.name, abs(tmsg - now), self.max_stamp_skew)
                self._warned_skew = True
            return now
        return tmsg

    def _cb(self, msg):
        t = self._pick_ts(msg)
        try:
            img_bgr = CvBridge().imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if img_bgr is None:
                rospy.logwarn_once("[%s] decode returned None, dropping.", self.name)
                return
            img = img_bgr[:, :, ::-1] if self.bgr_to_rgb else img_bgr  # RGB
            with self.lock:
                # 不复制，直接存引用，降低内存峰值
                self.buf.append((t, img))
                self.count += 1
            rospy.loginfo_throttle(1.0, "[%s] frames=%d", self.name, self.count)
        except Exception as e:
            rospy.logwarn("[%s] parse error: %s", self.name, e)

    def nearest(self, t_star, max_slop):
        with self.lock:
            if not self.buf:
                return None
            best = None
            best_dt = 1e9
            for (t, im) in self.buf:
                dt = abs(t - t_star)
                if dt < best_dt:
                    best, best_dt = (t, im), dt
            if best_dt > max_slop:
                return None
            return best  # (t, image)

# ---------- RGB-D ----------

class RGBDRecorder(object):
    """RGB-D 双缓存 + 最近邻对齐"""
    def __init__(self, color_topic, depth_topic, name='RGBD', maxlen=200, bgr_to_rgb=True,
                 img_stamp_mode='auto', max_stamp_skew=1.0,
                 want_color=True, want_depth=True):
        self.name = name
        self.bridge = CvBridge()
        self.bgr_to_rgb = bgr_to_rgb

        self.color_buf = collections.deque(maxlen=maxlen)
        self.depth_buf = collections.deque(maxlen=maxlen)
        self.lock = threading.Lock()

        self.want_color = bool(want_color)
        self.want_depth = bool(want_depth)

        self.color_is_comp = color_topic.endswith('/compressed')
        self.depth_is_comp = depth_topic.endswith('/compressedDepth') or depth_topic.endswith('/compressed')

        self.color_msg_type = CompressedImage if self.color_is_comp else Image
        self.depth_msg_type = CompressedImage if self.depth_is_comp else Image

        self.color_sub = None
        self.depth_sub = None
        if self.want_color:
            self.color_sub = rospy.Subscriber(color_topic, self.color_msg_type, self._cb_color, queue_size=10)
        if self.want_depth:
            self.depth_sub = rospy.Subscriber(depth_topic, self.depth_msg_type, self._cb_depth, queue_size=10)

        self.color_count = 0
        self.depth_count = 0

        self.img_stamp_mode = str(img_stamp_mode).lower()
        self.max_stamp_skew = float(max_stamp_skew)
        self._warned_skew = False

    def _pick_ts(self, msg):
        now = t_now()
        if self.img_stamp_mode == 'now':
            return now
        tmsg = None
        if hasattr(msg, 'header'):
            tmsg = t_from_stamp(msg.header.stamp)
        if tmsg is None:
            return now
        if self.img_stamp_mode == 'msg':
            return tmsg
        if abs(tmsg - now) > self.max_stamp_skew:
            if not self._warned_skew:
                rospy.logwarn("[%s] image stamp skew %.3fs > %.3fs, fallback to wall-time (once).",
                              self.name, abs(tmsg - now), self.max_stamp_skew)
                self._warned_skew = True
            return now
        return tmsg

    def _cb_color(self, msg):
        t = self._pick_ts(msg)
        try:
            if isinstance(msg, CompressedImage):
                np_arr = np.frombuffer(msg.data, np.uint8)
                img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    img_bgr = CvBridge().compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
            else:
                img_bgr = CvBridge().imgmsg_to_cv2(msg, desired_encoding='bgr8')

            if img_bgr is None:
                rospy.logwarn_once("[%s] color decode returned None, dropping.", self.name)
                return

            img = img_bgr[:, :, ::-1] if self.bgr_to_rgb else img_bgr
            with self.lock:
                # 不再 copy，减少内存峰值
                self.color_buf.append((t, img))
                self.color_count += 1
            rospy.loginfo_throttle(1.0, "[%s] color_count=%d depth_count=%d",
                                   self.name, self.color_count, self.depth_count)
        except Exception as e:
            rospy.logwarn("[%s] color parse error: %s", self.name, e)

    def _cb_depth(self, msg):
        t = self._pick_ts(msg)
        try:
            if isinstance(msg, CompressedImage):
                np_arr = np.frombuffer(msg.data, np.uint8)
                depth = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
                if depth is None:
                    depth = CvBridge().compressed_imgmsg_to_cv2(msg, desired_encoding='passthrough')
            else:
                depth = CvBridge().imgmsg_to_cv2(msg, desired_encoding='passthrough')

            if depth is None:
                rospy.logwarn_once("[%s] depth decode returned None, dropping.", self.name)
                return

            with self.lock:
                # 不再 copy
                self.depth_buf.append((t, depth))
                self.depth_count += 1
            rospy.loginfo_throttle(1.0, "[%s] color_count=%d depth_count=%d",
                                   self.name, self.color_count, self.depth_count)
        except Exception as e:
            rospy.logwarn("[%s] depth parse error: %s", self.name, e)

    def nearest(self, t_star, max_slop):
        with self.lock:
            if self.want_color and not self.want_depth:
                if not self.color_buf:
                    return None
                best_color, best_dt = None, 1e9
                for (t, rgb) in self.color_buf:
                    dt = abs(t - t_star)
                    if dt < best_dt:
                        best_color, best_dt = (t, rgb), dt
                if best_dt > max_slop:
                    return None
                return (best_color[0], (best_color[1], None))

            if not self.color_buf or not self.depth_buf:
                return None
            best_color, best_dt = None, 1e9
            for (t, rgb) in self.color_buf:
                dt = abs(t - t_star)
                if dt < best_dt:
                    best_color, best_dt = (t, rgb), dt
            if best_dt > max_slop:
                return None
            t_color = best_color[0]
            best_depth, best_dt2 = None, 1e9
            for (td, dep) in self.depth_buf:
                dt2 = abs(td - t_color)
                if dt2 < best_dt2:
                    best_depth, best_dt2 = (td, dep), dt2
            if best_dt2 > max_slop:
                return None
            return (t_color, (best_color[1], best_depth[1]))

# ------------------------ Aggregator ------------------------

class Aggregator(object):
    def __init__(self, workers, rate_hz=10.0, slop_sec=0.03, on_sample=None, required_keys=None):
        self.workers = workers
        self.rate_hz = float(rate_hz)
        self.slop    = float(slop_sec)
        self.on_sample = on_sample
        self.required = list(required_keys) if required_keys else list(workers.keys())
        self.timer = None
        self.enabled = False
        self.stats_lock = threading.Lock()
        self.n_ticks = 0
        self.n_kept  = 0
        self.drop_counter = collections.Counter()
        self._last_warn_ts = 0.0

    def start(self):
        if self.timer is None:
            period = 1.0 / self.rate_hz
            self.timer = rospy.Timer(rospy.Duration(period), self._tick, oneshot=False)
        self.enabled = True

    def stop(self):
        self.enabled = False

    def _tick(self, event):
        if not self.enabled:
            return
        t_star = event.current_real.to_sec() if hasattr(event, 'current_real') else t_now()

        picks = {}
        missing = []
        for key in self.required:
            worker = self.workers.get(key, None)
            if worker is None:
                missing.append(key)
                continue
            item = worker.nearest(t_star, self.slop)
            if item is None:
                missing.append(key)
            else:
                picks[key] = item

        if missing:
            with self.stats_lock:
                self.n_ticks += 1
            for k in missing:
                self.drop_counter[k] += 1
            now = time.time()
            if now - self._last_warn_ts > 1.0:
                rospy.logwarn("drop@t=%.3f missing=%s counts=%s",
                              t_star, missing, dict(self.drop_counter))
                self._last_warn_ts = now
            return

        with self.stats_lock:
            self.n_ticks += 1
            self.n_kept  += 1

        sample = {"t": float(np.mean([picks[k][0] for k in picks]))}
        if "arm"    in picks: sample["arm_q"]     = picks["arm"][1]
        if "grip"   in picks:
            gw = picks["grip"][1]
            sample["grip"] = int(gw[0]); sample["grip_width"] = float(gw[1])
        if "base"   in picks: sample["base_vel"]  = picks["base"][1]

        # 摄像头
        if "rs" in picks:
            rs_rgb, rs_depth = picks["rs"][1]
            sample["rs_rgb"] = rs_rgb
            if rs_depth is not None:
                sample["rs_depth"] = rs_depth
        if "kinect" in picks:
            k_rgb, k_depth = picks["kinect"][1]
            sample["k_rgb"] = k_rgb
            if k_depth is not None:
                sample["k_depth"] = k_depth
        if "kinect2" in picks:
            k2_rgb, k2_depth = picks["kinect2"][1]
            sample["k2_rgb"] = k2_rgb
            if k2_depth is not None:
                sample["k2_depth"] = k2_depth
        # 触觉图像（GelSight）
        if "tactile" in picks:
            sample["tactile_rgb"] = picks["tactile"][1]

        # 底座位姿
        if "base_pose" in picks:
            bp = picks["base_pose"][1]  # (7,)
            sample["base_pos"]  = bp[:3]
            sample["base_quat"] = bp[3:]

        if "ee" in  picks:
            ee = picks["ee"][1]
            sample["ee_pos"]   = ee[:3]
            sample["ee_rcols"] = ee[3:]
            
        # Force-Torque
        if "ft" in picks:
            sample["ft"] = picks["ft"][1]  # shape (6,)

        if self.on_sample:
            try:
                self.on_sample(sample)
            except Exception as e:
                rospy.logwarn("on_sample error: %s", e)

# ------------------------ Saver (async, atomic) ------------------------

class SaverWorker(object):
    """将样本异步保存为 .npz（原子写入 + 写后校验）"""
    def __init__(self, out_dir):
        self.out_dir = out_dir
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        self.q = queue.Queue()
        self.th = threading.Thread(target=self._loop, name="SaverWorker")
        self.th.daemon = True
        self.th.start()

    def save_async(self, payload):
        self.q.put(payload)

    def join(self):
        self.q.join()

    @staticmethod
    def _is_zipfile(path):
        try:
            return zipfile.is_zipfile(path)
        except Exception:
            return False

    # 
    def _loop(self):
        while not rospy.is_shutdown():
            payload = self.q.get()
            try:
                kind = payload.get("kind", "save")
                if kind == "save":
                    self._save_npz(payload)
                elif kind == "merge":
                    self._merge_shards(
                        base_path=payload["base_path"],
                        shard_keys=payload.get("shard_keys", []),
                        delete_parts=payload.get("delete_parts", True)
                    )
                else:
                    rospy.logwarn("Unknown saver job kind=%s", kind)
            except Exception as e:
                rospy.logerr("Save/Merge failed: %s\n%s", e, traceback.format_exc())
            finally:
                self.q.task_done()

    # 
    def _save_npz(self, payload):
        path = payload["path"]
        arrays = dict(payload["arrays"])
        meta = payload.get("meta", {})

        arrays["meta_json"] = np.array(json.dumps(meta), dtype=object)


        d = os.path.dirname(path)
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)

        tmp_path = path + ".tmp.npz"
        with open(tmp_path, 'wb') as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

        if not self._is_zipfile(path):
            bad_path = path + ".bad"
            try: os.rename(path, bad_path)
            except Exception: pass
            raise IOError("Written file is not a valid NPZ/ZIP (moved to: %s)" % bad_path)

        rospy.loginfo("Saved episode to %s (keys=%s)", path, list(arrays.keys()))


    def _merge_shards(self, base_path, shard_keys, delete_parts=True):
        """
        将 base_path 主文件 + 各 shard 文件合并为一个最终的 base_path，
        并按需删除 *_partXXX.npz 分片。
        """
        def part_idx(filename):
            m = re.search(r"_part(\d+)\.npz$", filename)
            return int(m.group(1)) if m else 1<<30

        # 1) 先把主文件里的小数组读出来
        merged = {}
        if os.path.exists(base_path):
            with np.load(base_path, allow_pickle=True) as d:
                for k in d.files:
                    merged[k] = d[k]

        # 2) 逐个键把分片拼接为一维 object 数组
        for key in shard_keys:
            pattern = base_path.replace(".npz", f"_{key}_part*.npz")
            parts = sorted(glob.glob(pattern), key=part_idx)
            if not parts:
                continue
            frames = []
            for p in parts:
                with np.load(p, allow_pickle=True) as d:
                    if key not in d.files:
                        continue
                    arr = d[key]
                    # 兼容：(N,) object 或 (N,...) 已解码数组
                    if isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1:
                        frames.extend(list(arr))
                    elif isinstance(arr, np.ndarray) and arr.ndim >= 1:
                        # 退化为逐帧切片；多数情况下不会走到这里
                        frames.extend([arr[i] for i in range(arr.shape[0])])
            # 一维 object 数组写回（避免 4D 指针阵列）
            out = np.empty((len(frames),), dtype=object)
            out[:] = frames
            merged[key] = out

        # 3) 保底：如果没有 meta_json，给一个（来自主文件或空 meta）
        if "meta_json" not in merged:
            merged["meta_json"] = np.array(json.dumps({}), dtype=object)

        # 4) 覆盖写回 base_path（原子替换）
        tmp_path = base_path + ".merge.tmp.npz"
        with open(tmp_path, "wb") as f:
            np.savez(f, **merged)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp_path, base_path)

        # 5) 清理分片
        if delete_parts:
            for key in shard_keys:
                for p in glob.glob(base_path.replace(".npz", f"_{key}_part*.npz")):
                    try: os.remove(p)
                    except Exception as e:
                        rospy.logwarn("Failed to remove shard %s: %s", p, e)

        rospy.loginfo("Merged shards into %s (keys=%s).", base_path, list(merged.keys()))
# ------------------------ Episode Orchestrator ------------------------

class EpisodeRecorder(object):
    def __init__(self, workers, out_dir='/tmp/darko_data', rate_hz=10.0, slop_sec=0.08,
                 rs_prewarm_frames=30, kinect_prewarm_frames=30,
                 meta_topics=None, required_keys=None):
        self.workers = workers
        self.out_dir = out_dir
        self.rate_hz = rate_hz
        self.slop_sec = slop_sec
        self.rs_prewarm_frames = int(rs_prewarm_frames)
        self.kinect_prewarm_frames = int(kinect_prewarm_frames)
        self.meta_topics = meta_topics or {}

        self.saver = SaverWorker(out_dir)
        self.agg = Aggregator(workers, rate_hz=rate_hz, slop_sec=slop_sec,
                              on_sample=self._on_sample, required_keys=required_keys)

        self._reset_buffers()
        self._state_lock = threading.Lock()
        self.recording = False
        self.episode_id = None

    def _save_sharded(self, base_path, arrays, shard=200):
        # 1) 先写“轻量”数组到主文件
        small_keys = ("t","arm_q","grip","grip_width","base_vel","base_pos","base_quat","ft","ee_pos","ee_rcols")
        small = {k: arrays[k] for k in small_keys if k in arrays}
        self.saver.save_async({"path": base_path, "arrays": small, "meta": self.meta})

        # 2) 大数组按帧分片写
        def push(key):
            v = arrays.get(key)
            if not (isinstance(v, np.ndarray) and v.dtype == object):
                return
            n = len(v)
            for s in range(0, n, shard):
                sub = v[s:s+shard]
                part = base_path.replace(".npz", f"_{key}_part{s//shard:03d}.npz")
                self.saver.save_async({"path": part, "arrays": {key: sub}, "meta": self.meta})

        for key in ("rs_rgb","rs_depth","k_rgb","k_depth","k2_rgb","k2_depth","tactile_rgb"):
            push(key)

    def start_episode(self, meta=None):
        with self._state_lock:
            if self.recording:
                rospy.logwarn("Episode already recording.")
                return False, "already recording"

            # 预热 RealSense
            if "rs" in self.workers and hasattr(self.workers["rs"], "color_count"):
                rs = self.workers["rs"]
                c0, d0 = rs.color_count, rs.depth_count
                need_c = max(1, self.rs_prewarm_frames)
                need_d = 0 if not getattr(rs, "want_depth", True) else max(3, min(self.rs_prewarm_frames // 6, 5))
                while ((rs.color_count - c0) < need_c or (rs.depth_count - d0) < need_d) and not rospy.is_shutdown():
                    rospy.loginfo_throttle(0.2, "Warming up RealSense: color=%d/%d depth=%d/%d",
                                           rs.color_count - c0, need_c,
                                           rs.depth_count - d0, need_d)
                    rospy.sleep(0.05)

            # 预热 Kinect（两路）
            for key in ["kinect", "kinect2"]:
                if key in self.workers and hasattr(self.workers[key], "color_count"):
                    k = self.workers[key]
                    kc0, kd0 = k.color_count, k.depth_count
                    k_need_c = max(1, self.kinect_prewarm_frames)
                    k_need_d = 0 if not getattr(k, "want_depth", True) else max(3, min(self.kinect_prewarm_frames // 6, 5))
                    while ((k.color_count - kc0) < k_need_c or (k.depth_count - kd0) < k_need_d) and not rospy.is_shutdown():
                        rospy.loginfo_throttle(0.2, "Warming up %s: color=%d/%d depth=%d/%d",
                                               k.name, k.color_count - kc0, k_need_c,
                                               k.depth_count - kd0, k_need_d)
                        rospy.sleep(0.05)

            # 预热 GelSight（触觉图像）
            if "tactile" in self.workers and hasattr(self.workers["tactile"], "count"):
                tac = self.workers["tactile"]
                c0  = tac.count
                need = max(1, rospy.get_param("~tactile_prewarm_frames", 5))
                while (tac.count - c0) < need and not rospy.is_shutdown():
                    rospy.loginfo_throttle(0.2, "Warming up %s: frames=%d/%d",
                                           tac.name, tac.count - c0, need)
                    rospy.sleep(0.05)

            self._reset_buffers()
            self.episode_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            self.meta = meta or {}
            self.meta.update({
                "episode_id": self.episode_id,
                "rate_hz": self.rate_hz,
                "slop_sec": self.slop_sec,
                "ros_time": t_now(),
                "topics": self.meta_topics
            })
            self.recording = True
            self.agg.start()
            rospy.loginfo("Episode %s started.", self.episode_id)
            return True, "started"

    def stop_episode(self, success=True):
        with self._state_lock:
            if not self.recording:
                return False, "not recording"
            self.agg.stop()
            self.recording = False
            arrays = self._pack_arrays()
            tag = "ok" if success else "abort"
            date_dir = time.strftime("%Y%m%d")
            save_dir = os.path.join(self.out_dir, date_dir)
            if not os.path.isdir(save_dir):
                os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, "episode_%s_%s.npz" % (self.episode_id, tag))
            payload = {"path": path, "arrays": arrays, "meta": self.meta}

            # self.saver.save_async(payload)
            shard = int(rospy.get_param("~shard_frames", 200))
            self._save_sharded(path, arrays, shard=shard)

            # 合并分片（异步排队）
            self.saver.save_async({
                "kind": "merge",
                "base_path": path,  # 仍然用 episode_..._ok.npz 这个文件名
                "shard_keys": ["rs_rgb","rs_depth","k_rgb","k_depth","k2_rgb","k2_depth","tactile_rgb"],
                "delete_parts": True  # 合并成功后删除所有 *_partXXX.npz
            })

            # 关键：立刻释放内存，避免保存阶段叠加峰值
            self._reset_buffers()

            rospy.loginfo("Episode %s stopped. queued to save: %s", self.episode_id, path)
            return True, "stopped"

    def shutdown(self):
        self.agg.stop()
        self.saver.join()

    # ---------- Internal ----------

    def _reset_buffers(self):
        self.t_list = []
        self.arm_q_list = []
        self.grip_list = []
        self.grip_width_list = []
        self.base_vel_list = []
        self.rs_rgb_list = []
        self.rs_depth_list = []
        self.k_rgb_list = []
        self.k_depth_list = []
        self.ee_pos_list = []
        self.ee_rcols_list = []
        self.k2_rgb_list = []
        self.k2_depth_list = []
        self.base_pos_list = []
        self.base_quat_list = []
        self.ft_list = []
        self.tactile_list = []

    def _on_sample(self, sample):
        self.t_list.append(float(sample["t"]))
        if "arm_q" in sample:       self.arm_q_list.append(sample["arm_q"].astype(np.float32, copy=False))
        if "grip" in sample:        self.grip_list.append(int(sample["grip"]))
        if "grip_width" in sample:  self.grip_width_list.append(float(sample["grip_width"]))
        if "base_vel" in sample:    self.base_vel_list.append(sample["base_vel"].astype(np.float32, copy=False))

        # 图像：不再 copy，直接保存引用；最终以对象数组写盘
        if "rs_rgb" in sample:      self.rs_rgb_list.append(sample["rs_rgb"])
        if "rs_depth" in sample:    self.rs_depth_list.append(sample["rs_depth"])
        if "k_rgb" in sample:       self.k_rgb_list.append(sample["k_rgb"])
        if "k_depth" in sample:     self.k_depth_list.append(sample["k_depth"])
        if "k2_rgb" in sample:      self.k2_rgb_list.append(sample["k2_rgb"])
        if "k2_depth" in sample:    self.k2_depth_list.append(sample["k2_depth"])

        if "base_pos" in sample:
            self.base_pos_list.append(np.asarray(sample["base_pos"], dtype=np.float32))
            self.base_quat_list.append(np.asarray(sample["base_quat"], dtype=np.float32))
        if "ee_pos" in sample:
            self.ee_pos_list.append(np.asarray(sample["ee_pos"], dtype=np.float32))
            self.ee_rcols_list.append(np.asarray(sample["ee_rcols"], dtype=np.float32))
            
        if "ft" in sample:
            self.ft_list.append(sample["ft"].astype(np.float32, copy=False))
        
        if "tactile_rgb" in sample:
            self.tactile_list.append(sample["tactile_rgb"])   

    def _pack_arrays(self):
        arrays = {
            "t": np.asarray(self.t_list, dtype=np.float64),
            "arm_q": safe_stack(self.arm_q_list),
            "grip": np.asarray(self.grip_list, dtype=np.int8),
            "grip_width": np.asarray(self.grip_width_list, dtype=np.float32),
            "base_vel": safe_stack(self.base_vel_list),

            # 关键：所有图像字段改为对象数组，避免 OOM
            "rs_rgb":   list_to_object_array(self.rs_rgb_list),
            "rs_depth": list_to_object_array(self.rs_depth_list),
            "k_rgb":    list_to_object_array(self.k_rgb_list),
            "k_depth":  list_to_object_array(self.k_depth_list),
            "k2_rgb":   list_to_object_array(self.k2_rgb_list),
            "k2_depth": list_to_object_array(self.k2_depth_list),

            "base_pos":  safe_stack(self.base_pos_list),
            "base_quat": safe_stack(self.base_quat_list),
            
            "ft": safe_stack(self.ft_list), 
            "tactile_rgb": list_to_object_array(self.tactile_list),
        }

        if hasattr(self, "ee_pos_list") and len(getattr(self, "ee_pos_list", [])) > 0:
            arrays["ee_pos"]  = safe_stack(self.ee_pos_list)
            arrays["ee_rcols"] = safe_stack(self.ee_rcols_list)
        return arrays

# ------------------------ ROS Node ------------------------

class DataRecorderNode(object):
    def __init__(self):
        rate_hz  = rospy.get_param("~rate_hz", 10.0)
        slop_sec = rospy.get_param("~slop_sec", 0.15)
        out_dir  = rospy.get_param("~out_dir", "/tmp/darko_data")

        enable_arm        = rospy.get_param("~enable_arm", True)
        enable_grip       = rospy.get_param("~enable_grip", True)
        enable_base       = rospy.get_param("~enable_base", True)
        enable_base_pose  = rospy.get_param("~enable_base_pose", True)

        enable_rs         = rospy.get_param("~enable_rs", True)
        enable_kinect     = rospy.get_param("~enable_kinect", True)
        enable_kinect2    = rospy.get_param("~enable_kinect2", True)
        require_ee        = rospy.get_param("~require_ee", True)

        enable_rs_depth       = rospy.get_param("~enable_rs_depth", True)
        enable_kinect_depth   = rospy.get_param("~enable_kinect_depth", True)
        enable_kinect2_depth  = rospy.get_param("~enable_kinect2_depth", True)
        
        enable_ft = rospy.get_param("~enable_ft", True)  # >>> NEW
        enable_tactile  = rospy.get_param("~enable_tactile", True)  # >>> NEW
        

        franka_joint_names = rospy.get_param("~franka_joint_names",
            ["panda_joint1","panda_joint2","panda_joint3","panda_joint4",
             "panda_joint5","panda_joint6","panda_joint7"])

        arm_topic  = rospy.get_param("~arm_joint_topic",   "/franka_state_controller/joint_states")
        grip_topic = rospy.get_param("~gripper_joint_topic","/franka_gripper/joint_states")
        base_topic = rospy.get_param("~base_odom_topic",   "/robot/robotnik_base_control/odom")
        fs_topic   = rospy.get_param("~franka_state_topic","/franka_state_controller/franka_states")

        rs_color = rospy.get_param("~rs_color_topic",  "/camera/color/image_raw")
        rs_depth = rospy.get_param("~rs_depth_topic",  "/camera/aligned_depth_to_color/image_raw")

        k_color  = rospy.get_param("~kinect_color_topic", "/robot/top_right_rgbd_camera_1/rgb/image_raw")
        k_depth  = rospy.get_param("~kinect_depth_topic", "/robot/top_right_rgbd_camera_1/depth_to_rgb/image_raw")

        k2_color = rospy.get_param("~kinect2_color_topic", "/robot/top_left_rgbd_camera_2/rgb/image_raw")
        k2_depth = rospy.get_param("~kinect2_depth_topic", "/robot/top_left_rgbd_camera_2/depth_to_rgb/image_raw")
        
        ft_topic  = rospy.get_param("~ft_topic", "/inertial_wrench_compensation/wrench_compensated")  # >>> NEW
        tactile_topic   = rospy.get_param("~tactile_topic", "/gelsight/image_raw")  # >>> NEW

        close_th        = rospy.get_param("~gripper_close_threshold", 0.002)
        rs_prewarm      = rospy.get_param("~rs_prewarm_frames", 30)
        kinect_prewarm  = rospy.get_param("~kinect_prewarm_frames", 30)

        img_stamp_mode = rospy.get_param("~img_stamp_mode", "auto")  # auto|msg|now
        max_stamp_skew = rospy.get_param("~max_stamp_skew", 1.0)
        

        arm  = FrankaArmRecorder(arm_topic, joint_names=franka_joint_names)
        grip = GripperRecorder(grip_topic, close_threshold=close_th)
        base = BaseRecorder(base_topic)
        ee   = FrankaEERecorder(fs_topic)
        base_pose = BasePoseRecorder(base_topic)

        # workers = {"arm": arm, "grip": grip, "base": base, "base_pose": base_pose}
        workers = {}
        if enable_arm:
            arm  = FrankaArmRecorder(arm_topic, joint_names=franka_joint_names)
            workers["arm"] = arm

        if enable_grip:
            grip = GripperRecorder(grip_topic, close_threshold=close_th)
            workers["grip"] = grip

        if enable_base:
            base = BaseRecorder(base_topic)
            workers["base"] = base

        if enable_base_pose:
            base_pose = BasePoseRecorder(base_topic)
            workers["base_pose"] = base_pose

        if require_ee:
            workers["ee"] = ee

        if enable_rs:
            rs = RGBDRecorder(
                rs_color, rs_depth, name='RealSense', bgr_to_rgb=True,
                img_stamp_mode=img_stamp_mode, max_stamp_skew=max_stamp_skew,
                want_color=True, want_depth=enable_rs_depth
            )
            workers["rs"] = rs
        if enable_kinect:
            kinect = RGBDRecorder(
                k_color, k_depth, name='Kinect', bgr_to_rgb=True,
                img_stamp_mode=img_stamp_mode, max_stamp_skew=max_stamp_skew,
                want_color=True, want_depth=enable_kinect_depth
            )
            workers["kinect"] = kinect
        if enable_kinect2:
            kinect2 = RGBDRecorder(
                k2_color, k2_depth, name='Kinect2', bgr_to_rgb=True,
                img_stamp_mode=img_stamp_mode, max_stamp_skew=max_stamp_skew,
                want_color=True, want_depth=enable_kinect2_depth
            )
            workers["kinect2"] = kinect2
            
        if enable_ft:
            ft = FTRecorder(ft_topic)
            workers["ft"] = ft  

        if enable_tactile:
            tactile = TactileRecorder(
                topic=tactile_topic, name='GelSight',
                img_stamp_mode=img_stamp_mode, max_stamp_skew=max_stamp_skew,
                bgr_to_rgb=True
            )
            workers["tactile"] = tactile   # >>> NEW

        # required = ["arm","grip","base","base_pose"]
        required = []
        if enable_arm:        required.append("arm")
        if enable_grip:       required.append("grip")
        if enable_base:       required.append("base")
        if enable_base_pose:  required.append("base_pose")

        if enable_rs:     required.append("rs")
        if enable_kinect: required.append("kinect")
        if enable_kinect2:required.append("kinect2")
        if require_ee:    required.append("ee")
        if enable_ft:     required.append("ft")
        if enable_tactile:required.append("tactile")     # >>> NEW

        meta_topics = {
            # "arm_joint_topic": arm_topic,
            # "gripper_joint_topic": grip_topic,
            # "base_odom_topic": base_topic,
            # "franka_state_topic": fs_topic,
            "arm_joint_topic":       arm_topic  if enable_arm       else "DISABLED",
            "gripper_joint_topic":   grip_topic if enable_grip      else "DISABLED",
            "base_odom_topic":       base_topic if enable_base      else "DISABLED",
            "franka_state_topic":    fs_topic   if require_ee       else "DISABLED",
            "rs_color_topic":     rs_color   if enable_rs           else "DISABLED",
            "rs_depth_topic":     (rs_depth if enable_rs_depth else "DISABLED") if enable_rs else "DISABLED",
            "kinect_color_topic": k_color    if enable_kinect       else "DISABLED",
            "kinect_depth_topic": (k_depth if enable_kinect_depth else "DISABLED") if enable_kinect else "DISABLED",
            "kinect2_color_topic": k2_color   if enable_kinect2      else "DISABLED",
            "kinect2_depth_topic": (k2_depth if enable_kinect2_depth else "DISABLED") if enable_kinect2 else "DISABLED",
            "ft_topic": ft_topic if enable_ft else "DISABLED",
            "tactile_topic": tactile_topic if enable_tactile else "DISABLED",  # >>> NEW
        }

        self.rec = EpisodeRecorder(
            workers, out_dir=out_dir, rate_hz=rate_hz, slop_sec=slop_sec,
            rs_prewarm_frames=rs_prewarm, kinect_prewarm_frames=kinect_prewarm,
            meta_topics=meta_topics, required_keys=required
        )

        self.start_srv = rospy.Service("~start_episode", Trigger, self._srv_start)
        self.stop_srv  = rospy.Service("~stop_episode",  Trigger, self._srv_stop)

        rospy.loginfo("DataRecorderNode ready. rate=%.2f Hz slop=%.3f s out_dir=%s",
                      rate_hz, slop_sec, out_dir)
        rospy.loginfo("Cams enabled: rs=%s(depth=%s), kinect=%s(depth=%s), kinect2=%s(depth=%s) "
                      "(img_stamp_mode=%s, max_skew=%.3fs)",
                      enable_rs, enable_rs_depth, enable_kinect, enable_kinect_depth,
                      enable_kinect2, enable_kinect2_depth,
                      img_stamp_mode, max_stamp_skew)
        rospy.loginfo("Call services: rosservice call %s/start_episode {} ; rosservice call %s/stop_episode {}",
                      rospy.get_name(), rospy.get_name())

    def _srv_start(self, req):
        ok, msg = self.rec.start_episode(meta={"node": rospy.get_name()})
        return TriggerResponse(success=ok, message=msg)

    def _srv_stop(self, req):
        ok, msg = self.rec.stop_episode(success=True)
        return TriggerResponse(success=ok, message=msg)

    def shutdown(self):
        self.rec.shutdown()

# ------------------------ main ------------------------

def main():
    rospy.init_node("darko_tabletask_datarecord_1", anonymous=False)
    node = DataRecorderNode()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()

if __name__ == "__main__":
    main()