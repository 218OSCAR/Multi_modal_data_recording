#!/usr/bin/env python3
import sys, os
import numpy as np
import matplotlib.pyplot as plt

def is_image_like(arr):
    # (H,W), (H,W,1/3), (N,H,W,1/3)
    if arr.ndim == 2:
        return True
    if arr.ndim == 3 and arr.shape[-1] in (1,3,4):
        return True
    if arr.ndim == 4 and arr.shape[-1] in (1,3,4):
        return True
    return False

def is_timeseries_like(arr):
    # (N, D) or (N,) 且不是图像
    return (arr.ndim in (1,2)) and (arr.size > 0) and not is_image_like(arr)

def show_image(arr, title):
    # 取第一帧
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[...,0]

    plt.figure()
    if arr.ndim == 2:
        # 灰度/深度
        # 做一个稳妥的可视化归一化（忽略极端值）
        a = arr.astype(np.float32)
        finite = np.isfinite(a)
        if finite.any():
            vmin = np.percentile(a[finite], 1)
            vmax = np.percentile(a[finite], 99)
            if vmax > vmin:
                plt.imshow(a, vmin=vmin, vmax=vmax, cmap='viridis')
            else:
                plt.imshow(a, cmap='viridis')
        else:
            plt.imshow(a, cmap='viridis')
    else:
        # RGB 或 RGBA
        # 若是深度伪彩已经转成3通道，这里会直接显示
        # 若是 uint16 的深度误判成3通道，就做一次归一化
        if arr.dtype == np.uint16:
            a = arr.astype(np.float32)
            a = (a - a.min()) / (a.max() - a.min() + 1e-9)
            plt.imshow(a)
        else:
            plt.imshow(arr)
    plt.title(title)
    plt.axis('off')

def show_timeseries(arr, title, max_cols=6):
    y = arr
    if y.ndim == 1:
        y = y[:, None]
    ncols = min(y.shape[1], max_cols)
    plt.figure()
    for i in range(ncols):
        plt.plot(y[:, i], label=f'ch{i}')
    plt.title(title + f' (first {ncols} ch)')
    plt.xlabel('timestep')
    plt.ylabel('value')
    plt.legend()

def main(path):
    if not os.path.exists(path):
        print(f'File not found: {path}')
        return
    data = np.load(path, allow_pickle=True)
    keys = sorted(list(data.keys()))
    print('=== NPZ CONTENTS ===')
    for k in keys:
        arr = data[k]
        try:
            shape = arr.shape
            dtype = arr.dtype
        except Exception:
            shape = '<?>'
            dtype = '<?>'
        print(f'- {k}: shape={shape}, dtype={dtype}')

    # 先找“看起来像图像/视频”的键显示
    for k in keys:
        arr = data[k]
        if isinstance(arr, np.ndarray) and is_image_like(arr):
            # 猜测是深度 or RGB：根据 dtype 和通道数做标题提示
            tag = 'image'
            if arr.ndim in (2,3) and (arr.dtype in (np.float32, np.float64, np.uint16)):
                tag = 'depth_or_gray'
            show_image(arr, f'{k} ({tag})')

    # 再找时序类（如 FT/IMU/timestamps/poses）
    for k in keys:
        arr = data[k]
        if isinstance(arr, np.ndarray) and is_timeseries_like(arr) and arr.size>0:
            show_timeseries(arr, f'{k}: timeseries')

    # 如果有 timestamp 类向量，单独打印头尾时间
    for name_hint in ['timestamp','timestamps','time','times']:
        for k in keys:
            if name_hint in k.lower():
                arr = data[k]
                if isinstance(arr, np.ndarray) and arr.ndim==1 and arr.size>1:
                    print(f'[{k}] first={arr[0]} last={arr[-1]} count={arr.size}')

    plt.show()

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python3 visualize_episode.py <episode_file.npz>')
    else:
        main(sys.argv[1])





# #!/usr/bin/env python3
# import sys, os
# import numpy as np
# import matplotlib.pyplot as plt
# import cv2  # 新增：用来解码压缩字节

# # -------- 新增：解码一帧（支持 ndarray / uint8字节 / bytes） --------
# def decode_obj_frame(x):
#     # x 可能是：np.ndarray(H,W,C) / np.ndarray(uint8, 1D) / bytes
#     if isinstance(x, np.ndarray):
#         if x.dtype == np.uint8 and x.ndim == 1:
#             img = cv2.imdecode(x, cv2.IMREAD_UNCHANGED)
#             if img is None: return None
#             return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
#         return x
#     if isinstance(x, (bytes, bytearray)):
#         buf = np.frombuffer(x, dtype=np.uint8)
#         img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
#         if img is None: return None
#         return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
#     return None

# # -------- 修改：判断是否“图像容器” --------
# def is_image_like_array(arr):
#     """原生图像数组：(H,W) 或 (H,W,1/3/4) 或 (N,H,W,1/3/4)"""
#     if not isinstance(arr, np.ndarray): return False
#     if arr.ndim == 2: return True
#     if arr.ndim == 3 and arr.shape[-1] in (1,3,4): return True
#     if arr.ndim == 4 and arr.shape[-1] in (1,3,4): return True
#     return False

# def is_image_container(arr):
#     """一维 object 容器：(N,) 且首元素可被 decode 成图像"""
#     if not (isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1):
#         return False
#     if arr.size == 0: return False
#     sample = arr[0]
#     img = decode_obj_frame(sample)
#     return isinstance(img, np.ndarray) and img.ndim in (2,3)

# # -------- 修改：时序判定里排除图像容器 --------
# def is_timeseries_like(arr):
#     if not isinstance(arr, np.ndarray): return False
#     if arr.size == 0: return False
#     if is_image_like_array(arr) or is_image_container(arr):
#         return False
#     return arr.ndim in (1,2)

# # -------- 修改：单帧显示，自动处理 object 容器 --------
# def show_image_first(arr, title):
#     """显示数组的第一帧；支持 (H,W[..])、(N,H,W[..])，或 (N,) object 容器"""
#     # 取第一帧
#     if isinstance(arr, np.ndarray) and arr.dtype == object and arr.ndim == 1:
#         if arr.size == 0:
#             print(f"{title}: empty"); return
#         frame = decode_obj_frame(arr[0])
#         if frame is None:
#             print(f"{title}: cannot decode first frame"); return
#         img = frame
#     else:
#         img = arr
#         if img.ndim == 4: img = img[0]
#         if img.ndim == 3 and img.shape[-1] == 1: img = img[..., 0]

#     plt.figure()
#     if img.ndim == 2:
#         a = img.astype(np.float32)
#         finite = np.isfinite(a)
#         if finite.any():
#             vmin = np.percentile(a[finite], 1)
#             vmax = np.percentile(a[finite], 99)
#             if vmax > vmin:
#                 plt.imshow(a, vmin=vmin, vmax=vmax, cmap='viridis')
#             else:
#                 plt.imshow(a, cmap='viridis')
#         else:
#             plt.imshow(a, cmap='viridis')
#     else:
#         if img.dtype == np.uint16:
#             a = img.astype(np.float32)
#             a = (a - a.min()) / (a.max() - a.min() + 1e-9)
#             plt.imshow(a)
#         else:
#             plt.imshow(img)
#     plt.title(title); plt.axis('off')

# def show_timeseries(arr, title, max_cols=6):
#     y = arr
#     if y.ndim == 1:
#         y = y[:, None]
#     ncols = min(y.shape[1], max_cols)
#     plt.figure()
#     for i in range(ncols):
#         plt.plot(y[:, i], label=f'ch{i}')
#     plt.title(title + f' (first {ncols} ch)')
#     plt.xlabel('timestep'); plt.ylabel('value'); plt.legend()

# def main(path):
#     if not os.path.exists(path):
#         print(f'File not found: {path}'); return
#     data = np.load(path, allow_pickle=True)
#     keys = sorted(list(data.keys()))
#     print('=== NPZ CONTENTS ===')
#     for k in keys:
#         arr = data[k]
#         try:
#             shape, dtype = arr.shape, arr.dtype
#         except Exception:
#             shape, dtype = '<?>', '<?>'
#         print(f'- {k}: shape={shape}, dtype={dtype}')

#     # 先显示图像类：原生图像数组 或 一维 object 图像容器
#     for k in keys:
#         arr = data[k]
#         if is_image_like_array(arr) or is_image_container(arr):
#             # 粗略猜测类型标签
#             tag = 'image'
#             if is_image_like_array(arr):
#                 if (arr.ndim in (2,3)) and (arr.dtype in (np.float32, np.float64, np.uint16)):
#                     tag = 'depth_or_gray'
#             else:
#                 # object 容器：尝试解码后判断
#                 f0 = decode_obj_frame(arr[0]) if len(arr) > 0 else None
#                 if isinstance(f0, np.ndarray) and f0.ndim in (2,3) and f0.dtype in (np.float32, np.float64, np.uint16):
#                     tag = 'depth_or_gray'
#             show_image_first(arr, f'{k} ({tag})')

#     # 再显示时序类
#     for k in keys:
#         arr = data[k]
#         if is_timeseries_like(arr):
#             show_timeseries(arr, f'{k}: timeseries')

#     # 打印时间戳范围（若有）
#     for name_hint in ['timestamp','timestamps','time','times','t']:
#         for k in keys:
#             if name_hint == 't' and k != 't': continue
#             if name_hint in k.lower():
#                 arr = data[k]
#                 if isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.size > 1 and arr.dtype != object:
#                     print(f'[{k}] first={arr[0]} last={arr[-1]} count={arr.size}')

#     plt.show()

# if __name__ == '__main__':
#     if len(sys.argv) < 2:
#         print('Usage: python3 visualize_episode.py <episode_file.npz>')
#     else:
#         main(sys.argv[1])
