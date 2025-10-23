import numpy as np

data = np.load("/home/mirmi/forceros_ws/src/TacUmi_data/20251012/episode_20251012_183922_461fe6_ok.npz", allow_pickle=True)
rs = data["ft"]          # rs.shape == (N,), rs.dtype == object
print(rs.shape, rs.dtype)    # (N,) object
print(rs[0].shape)           # -> (H, W, 3)  这就是那三维

# 还原回 (N, H, W, 3)（前提：所有帧形状一致）
stacked = np.stack(list(rs), axis=0)
print(stacked.shape)         # -> (N, H, W, 3)
