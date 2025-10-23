#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, re, sys, csv
import numpy as np
import cv2

def ensure_dir(p):
    if not os.path.isdir(p):
        os.makedirs(p, exist_ok=True)

def parse_tag_from_filename(npz_path):
    """
    从 episode_YYYYMMDD_HHMMSS_xxxxxx_ok.npz 里提取时间标签 HHMMSS
    """
    m = re.search(r"episode_\d{8}_(\d{6})_", os.path.basename(npz_path))
    return m.group(1) if m else "unknown"

def iter_frames(arr):
    """
    迭代返回帧 ndarray（RGB）。兼容：
      - (N,) object，元素为 HxWx{1,3,4}
      - (N,H,W,*) 四维堆叠
      - (H,W,*) 单帧
    """
    if not isinstance(arr, np.ndarray):
        return
    # (N,) object
    if arr.dtype == object and arr.ndim == 1:
        for i in range(arr.shape[0]):
            frame = arr[i]
            if isinstance(frame, np.ndarray):
                yield frame
    # (N,H,W,C)
    elif arr.ndim == 4:
        for i in range(arr.shape[0]):
            yield arr[i]
    # (H,W,[C]) 单帧
    elif arr.ndim in (2,3):
        yield arr
    else:
        return

def save_rgb_frames(arr, out_dir, prefix="frame"):
    """
    将 RGB/RGBA/灰度帧逐一保存为 PNG。
    OpenCV 写 PNG 期望 BGR；我们把 RGB→BGR，灰度直接写。
    """
    ensure_dir(out_dir)
    # 统计帧数用于零填充
    n = 0
    # 先快速拿个估计
    if isinstance(arr, np.ndarray):
        if arr.dtype == object and arr.ndim == 1:
            n = arr.shape[0]
        elif arr.ndim == 4:
            n = arr.shape[0]
        elif arr.ndim in (2,3):
            n = 1
    pad = max(5, len(str(max(n-1, 0))))
    count = 0

    for idx, frame in enumerate(iter_frames(arr)):
        img = frame
        if img is None:
            continue

        # 处理通道/类型：期望 uint8
        if img.ndim == 2:
            out = img  # 灰度
        elif img.ndim == 3:
            if img.shape[-1] == 3:
                # RGB -> BGR
                out = img[..., ::-1]
            elif img.shape[-1] == 4:
                # RGBA -> BGR，忽略 alpha
                out = img[..., :3][..., ::-1]
            elif img.shape[-1] == 1:
                out = img[..., 0]
            else:
                # 非标准通道，尽量降到 3 或 1
                out = img[..., :3][..., ::-1] if img.shape[-1] >= 3 else img[..., 0]
        else:
            # 不支持的形状，跳过
            continue

        # 归一化到 uint8（如果不是）
        if out.dtype != np.uint8:
            # 对深度/浮点等，做稳妥归一化
            a = out.astype(np.float32)
            amin, amax = np.nanmin(a), np.nanmax(a)
            if not np.isfinite(amin) or not np.isfinite(amax) or amax <= amin:
                a = np.nan_to_num(a, nan=0.0)
                a = np.clip(a, 0.0, 1.0)
            else:
                a = (a - amin) / (amax - amin + 1e-9)
            out = (a * 255.0).astype(np.uint8)

        fname = f"{prefix}_{str(idx).zfill(pad)}.png"
        cv2.imwrite(os.path.join(out_dir, fname), out)
        count += 1

    return count

def export_episode(npz_path):
    if not os.path.exists(npz_path):
        print(f"File not found: {npz_path}")
        return 1

    tag = parse_tag_from_filename(npz_path)
    base_dir = os.path.dirname(npz_path)

    tactile_dir = os.path.join(base_dir, f"tactile_img_{tag}")
    rs_dir      = os.path.join(base_dir, f"rs_img_{tag}")
    ft_csv_path = os.path.join(base_dir, f"ft_{tag}.csv")

    # 读数据
    with np.load(npz_path, allow_pickle=True) as data:
        keys = set(data.files)

        # 1) 导出 tactile_rgb
        if "tactile_rgb" in keys:
            print("Exporting tactile_rgb frames...")
            n_tac = save_rgb_frames(data["tactile_rgb"], tactile_dir, prefix="frame")
            print(f"tactile_rgb -> {tactile_dir} ({n_tac} frames)")
        else:
            print("Key tactile_rgb not found.")

        # 2) 导出 rs_rgb（RealSense）
        # 你的键名在文件里叫 rs_rgb（之前日志中即此名）
        if "rs_rgb" in keys:
            print("Exporting rs_rgb frames...")
            n_rs = save_rgb_frames(data["rs_rgb"], rs_dir, prefix="frame")
            print(f"rs_rgb -> {rs_dir} ({n_rs} frames)")
        else:
            # 有些人会叫 realsense_rgb，做个兜底
            if "realsense_rgb" in keys:
                print("Exporting realsense_rgb frames...")
                n_rs = save_rgb_frames(data["realsense_rgb"], rs_dir, prefix="frame")
                print(f"realsense_rgb -> {rs_dir} ({n_rs} frames)")
            else:
                print("Key rs_rgb not found.")

        # 3) 写 ft + timestamp 到 CSV
        if "ft" in keys:
            ft = data["ft"]              # 形状 (N,6)
            t  = data["t"] if "t" in keys else None  # 形状 (N,)
            n  = ft.shape[0]
            if t is not None:
                n = min(n, t.shape[0])
            with open(ft_csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"] if t is not None else
                           ["index", "Fx", "Fy", "Fz", "Tx", "Ty", "Tz"])
                for i in range(n):
                    row = ([float(t[i])] if t is not None else [i]) + [float(x) for x in ft[i].tolist()]
                    w.writerow(row)
            print(f"ft -> {ft_csv_path} ({n} rows)")
        else:
            print("Key ft not found; skip CSV.")

    print("Done.")
    return 0

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 export_episode_frames.py <episode_file.npz>")
        sys.exit(2)
    sys.exit(export_episode(sys.argv[1]))
