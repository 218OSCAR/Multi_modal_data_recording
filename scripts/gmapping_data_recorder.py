#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GMAPPING ??????Darko ???
- ????? tick??? Kinect2 RGB+Depth??????????vx, vy, wz?
- ??? + slop ???????????? .npz
- ????????+????????????
"""

from __future__ import print_function
import os, sys, json, time, threading, collections, uuid, traceback
import numpy as np

import rospy
from std_srvs.srv import Trigger, TriggerResponse

from sensor_msgs.msg import Image, CompressedImage, LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid
from cv_bridge import CvBridge
import cv2

try:
    import queue
except Exception:
    import Queue as queue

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
    if len(arr_list) == 0:
        return np.array([])
    first_shape = np.shape(arr_list[0])
    same = all(np.shape(a) == first_shape for a in arr_list)
    if same:
        return np.stack(arr_list, axis=axis)
    else:
        return np.array(arr_list, dtype=object)

# ------------------------ Base Worker ------------------------

class RecorderWorker(object):
    """???? topic?????? (t, data) ????"""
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
        """? buf ??? t_star ???? |dt|<=max_slop ???"""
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

class BaseRecorder(RecorderWorker):
    """/odom -> (vx, vy, wz)"""
    def __init__(self, topic='/robot/robotnik_base_control/odom'):
        def parse_odom(msg):
            vx = float(msg.twist.twist.linear.x)
            vy = float(msg.twist.twist.linear.y)
            wz = float(msg.twist.twist.angular.z)
            return np.asarray([vx, vy, wz], dtype=np.float32)
        super(BaseRecorder, self).__init__(topic, Odometry, parse_odom, maxlen=2000, name='Base')

class LaserRecorder(RecorderWorker):
    """LaserScan -> ranges(float32[N]) ??????(angle_min, angle_inc, angle_max)"""
    def __init__(self, topic, name='Laser'):
        def parse_scan(msg):
            ranges = np.asarray(msg.ranges, dtype=np.float32)
            info = np.asarray([msg.angle_min, msg.angle_increment, msg.angle_max], dtype=np.float32)
            # ????? intensities??????
            return (ranges, info)
        super(LaserRecorder, self).__init__(topic, LaserScan, parse_scan, maxlen=600, name=name)

# ---------- RGB-D??? raw/compressed/compressedDepth? ----------

class RGBDRecorder(object):
    """
    ?? RGB ? Depth??????nearest(t*, slop) -> (t_color, (rgb, depth|None))
    """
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
        # auto??????? wall-time ?????????????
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
                    img_bgr = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
            else:
                img_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if img_bgr is None:
                rospy.logwarn_once("[%s] color decode returned None, dropping.", self.name)
                return
            img = img_bgr[:, :, ::-1] if self.bgr_to_rgb else img_bgr
            with self.lock:
                self.color_buf.append((t, img.copy()))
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
                    depth = self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='passthrough')
            else:
                depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if depth is None:
                rospy.logwarn_once("[%s] depth decode returned None, dropping.", self.name)
                return
            with self.lock:
                self.depth_buf.append((t, depth.copy()))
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
    """????? tick?? required_keys ???????|dt|<=slop ???"""
    def __init__(self, workers, rate_hz=10.0, slop_sec=0.08, on_sample=None, required_keys=None):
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

        # ????
        sample = {"t": float(np.mean([picks[k][0] for k in picks]))}
        if "base" in picks:
            sample["base_vel"] = picks["base"][1]
        if "kinect" in picks:
            k_rgb, k_depth = picks["kinect"][1]
            sample["k_rgb"] = k_rgb
            if k_depth is not None:
                sample["k_depth"] = k_depth
        if "front_laser" in picks:
            ranges, info = picks["front_laser"][1]
            sample["front_scan"] = ranges
            sample["front_scan_info"] = info
        if "rear_laser" in picks:
            ranges, info = picks["rear_laser"][1]
            sample["rear_scan"] = ranges
            sample["rear_scan_info"] = info
        if "map" in picks:
            # ???????????
            sample["map_grid"] = picks["map"][1]

        if self.on_sample:
            try:
                self.on_sample(sample)
            except Exception as e:
                rospy.logwarn("on_sample error: %s", e)

# ------------------------ Saver (async) ------------------------

class SaverWorker(object):
    """????? .npz"""
    def __init__(self, out_dir):
        self.out_dir = out_dir
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        self.q = queue.Queue()
        self.th = threading.Thread(target=self._loop)
        try:
            self.th.daemon = True
        except Exception:
            pass
        self.th.start()

    def save_async(self, payload):
        self.q.put(payload)

    def join(self):
        self.q.join()

    def _loop(self):
        while not rospy.is_shutdown():
            payload = self.q.get()
            try:
                path = payload["path"]
                arrays = payload["arrays"]
                meta = payload.get("meta", {})
                arrays = dict(arrays)
                arrays["meta_json"] = np.array(json.dumps(meta), dtype=object)
                np.savez_compressed(path, **arrays)
                rospy.loginfo("Saved episode to %s (keys=%s)", path, list(arrays.keys()))
            except Exception as e:
                rospy.logerr("Save failed: %s\n%s", e, traceback.format_exc())
            finally:
                self.q.task_done()

# ------------------------ Episode Orchestrator ------------------------

class EpisodeRecorder(object):
    def __init__(self, workers, out_dir='/tmp/darko_gmapping_data', rate_hz=10.0, slop_sec=0.08,
                 kinect_prewarm_frames=30, meta_topics=None, required_keys=None):
        self.workers = workers
        self.out_dir = out_dir
        self.rate_hz = rate_hz
        self.slop_sec = slop_sec
        self.kinect_prewarm_frames = int(kinect_prewarm_frames)
        self.meta_topics = meta_topics or {}

        self.saver = SaverWorker(out_dir)
        self.agg = Aggregator(workers, rate_hz=rate_hz, slop_sec=slop_sec,
                              on_sample=self._on_sample, required_keys=required_keys)

        self._reset_buffers()
        self._state_lock = threading.Lock()
        self.recording = False
        self.episode_id = None

    def start_episode(self, meta=None):
        with self._state_lock:
            if self.recording:
                rospy.logwarn("Episode already recording.")
                return False, "already recording"

            # Kinect ???????????????
            if "kinect" in self.workers and hasattr(self.workers["kinect"], "color_count"):
                k = self.workers["kinect"]
                kc0 = k.color_count
                kd0 = k.depth_count
                need_c = max(1, self.kinect_prewarm_frames)
                need_d = max(3, min(self.kinect_prewarm_frames // 6, 5)) if getattr(k, "want_depth", True) else 0
                while ((k.color_count - kc0) < need_c or (k.depth_count - kd0) < need_d) and not rospy.is_shutdown():
                    rospy.loginfo_throttle(0.2, "Warming up Kinect: color=%d/%d depth=%d/%d",
                                           k.color_count - kc0, need_c,
                                           k.depth_count - kd0, need_d)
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
                os.makedirs(save_dir)
            path = os.path.join(save_dir, "episode_%s_%s.npz" % (self.episode_id, tag))
            payload = {"path": path, "arrays": arrays, "meta": self.meta}
            self.saver.save_async(payload)
            rospy.loginfo("Episode %s stopped. queued to save: %s", self.episode_id, path)
            return True, "stopped"

    def shutdown(self):
        self.agg.stop()
        self.saver.join()

    # ---------- Internal ----------

    def _reset_buffers(self):
        self.t_list = []
        self.base_vel_list = []

        self.k_rgb_list = []
        self.k_depth_list = []

        self.front_scan_list = []
        self.front_info_list = []
        self.rear_scan_list = []
        self.rear_info_list = []

        self.map_grid_list = []   # ??

    def _on_sample(self, sample):
        self.t_list.append(float(sample["t"]))
        if "base_vel" in sample:   self.base_vel_list.append(sample["base_vel"].astype(np.float32, copy=False))
        if "k_rgb" in sample:      self.k_rgb_list.append(sample["k_rgb"].copy())
        if "k_depth" in sample:    self.k_depth_list.append(sample["k_depth"].copy())

        if "front_scan" in sample:
            self.front_scan_list.append(sample["front_scan"].astype(np.float32, copy=False))
            self.front_info_list.append(sample["front_scan_info"].astype(np.float32, copy=False))
        if "rear_scan" in sample:
            self.rear_scan_list.append(sample["rear_scan"].astype(np.float32, copy=False))
            self.rear_info_list.append(sample["rear_scan_info"].astype(np.float32, copy=False))

        if "map_grid" in sample:
            self.map_grid_list.append(sample["map_grid"])

    def _pack_arrays(self):
        arrays = {
            "t": np.asarray(self.t_list, dtype=np.float64),
            "base_vel": safe_stack(self.base_vel_list),
            "k_rgb": safe_stack(self.k_rgb_list),
            "k_depth": safe_stack(self.k_depth_list),
            "front_scan": safe_stack(self.front_scan_list),
            "front_scan_info": safe_stack(self.front_info_list),
            "rear_scan": safe_stack(self.rear_scan_list),
            "rear_scan_info": safe_stack(self.rear_info_list),
        }
        if len(self.map_grid_list) > 0:
            arrays["map_grid"] = safe_stack(self.map_grid_list)
        return arrays

# ------------------------ ROS Node ------------------------

class MapRecorder(RecorderWorker):
    """????/map -> OccupancyGrid ?????int8?????????"""
    def __init__(self, topic='/map'):
        def parse_map(msg):
            # ? map data(list[int8]) reshape ? (h, w)
            w = int(msg.info.width); h = int(msg.info.height)
            data = np.asarray(msg.data, dtype=np.int8).reshape((h, w), order='C')
            return data
        super(MapRecorder, self).__init__(topic, OccupancyGrid, parse_map, maxlen=50, name='Map')

class DataRecorderNode(object):
    def __init__(self):
        # ????
        rate_hz  = rospy.get_param("~rate_hz", 10.0)
        slop_sec = rospy.get_param("~slop_sec", 0.15)
        out_dir  = rospy.get_param("~out_dir", "/home/robot/centralai_ws/data/gmapping_data")

        # ?????
        enable_kinect  = rospy.get_param("~enable_kinect", True)
        enable_map     = rospy.get_param("~enable_map", False)  # ????? map????
        enable_depth   = rospy.get_param("~enable_kinect_depth", True)

        # ??????????
        base_topic  = rospy.get_param("~base_odom_topic",   "/robot/robotnik_base_control/odom")
        fl_topic    = rospy.get_param("~front_laser_topic", "/robot/front_laser/scan")
        rl_topic    = rospy.get_param("~rear_laser_topic",  "/robot/rear_laser/scan")

        # Kinect2????? ir/compressed ? depth_to_rgb/compressed
        k_color     = rospy.get_param("~kinect_color_topic",
                                      "/robot/top_right_rgbd_camera_2/rgb/image_raw/compressed")
        k_depth     = rospy.get_param("~kinect_depth_topic",
                                      "/robot/top_right_rgbd_camera_2/depth_to_rgb/image_raw/compressed")

        map_topic   = rospy.get_param("~map_topic", "/map")

        # ???????
        img_stamp_mode = rospy.get_param("~img_stamp_mode", "auto")  # auto|msg|now
        max_stamp_skew = rospy.get_param("~max_stamp_skew", 1.0)

        kinect_prewarm  = rospy.get_param("~kinect_prewarm_frames", 30)

        # Workers
        base = BaseRecorder(base_topic)
        front_laser = LaserRecorder(fl_topic, name='FrontLaser')
        rear_laser  = LaserRecorder(rl_topic, name='RearLaser')

        workers = {"base": base, "front_laser": front_laser, "rear_laser": rear_laser}

        if enable_kinect:
            kinect = RGBDRecorder(
                k_color, k_depth, name='Kinect2', bgr_to_rgb=True,
                img_stamp_mode=img_stamp_mode, max_stamp_skew=max_stamp_skew,
                want_color=True, want_depth=enable_depth
            )
            workers["kinect"] = kinect

        if enable_map:
            workers["map"] = MapRecorder(map_topic)

        # ?????????
        required = ["base", "front_laser", "rear_laser"]
        if enable_kinect: required.append("kinect")
        if enable_map:    required.append("map")

        meta_topics = {
            "base_odom_topic": base_topic,
            "front_laser_topic": fl_topic,
            "rear_laser_topic": rl_topic,
            "kinect_color_topic": k_color if enable_kinect else "DISABLED",
            "kinect_depth_topic": (k_depth if enable_depth else "DISABLED") if enable_kinect else "DISABLED",
            "map_topic": map_topic if enable_map else "DISABLED",
        }

        self.rec = EpisodeRecorder(
            workers, out_dir=out_dir, rate_hz=rate_hz, slop_sec=slop_sec,
            kinect_prewarm_frames=kinect_prewarm, meta_topics=meta_topics, required_keys=required
        )

        # Services
        self.start_srv = rospy.Service("~start_episode", Trigger, self._srv_start)
        self.stop_srv  = rospy.Service("~stop_episode",  Trigger, self._srv_stop)

        rospy.loginfo("GMAPPING DataRecorder ready. rate=%.2f Hz slop=%.3f s out_dir=%s",
                      rate_hz, slop_sec, out_dir)
        rospy.loginfo("Topics: base=%s, front_laser=%s, rear_laser=%s", base_topic, fl_topic, rl_topic)
        rospy.loginfo("Kinect: enabled=%s depth=%s color=%s depth_topic=%s (img_stamp_mode=%s, max_skew=%.3fs)",
                      enable_kinect, enable_depth, k_color, k_depth, img_stamp_mode, max_stamp_skew)
        rospy.loginfo("Map recording: %s (%s)", "ENABLED" if enable_map else "DISABLED", map_topic)
        rospy.loginfo("Call services: rosservice call %s/start_episode {} ; rosservice call %s/stop_episode {}",
                      rospy.get_name(), rospy.get_name())

    def _srv_start(self, req):
        ok, msg = self.rec.start_episode(meta={"node": rospy.get_name()})
        return TriggerResponse(success=ok, message=msg)

    def _srv_stop(self, req):
        try:
            ok, msg = self.rec.stop_episode(success=True)
            return TriggerResponse(success=ok, message=msg)
        except Exception as e:
            rospy.logerr("stop_episode crashed: %s\n%s", e, traceback.format_exc())
            return TriggerResponse(success=False, message="stop failed: {}".format(e))

    def shutdown(self):
        self.rec.shutdown()

# ------------------------ main ------------------------

def main():
    rospy.init_node("gmapping_data_recorder", anonymous=False)
    node = DataRecorderNode()
    rospy.on_shutdown(node.shutdown)
    rospy.spin()

if __name__ == "__main__":
    main()
