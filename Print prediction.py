# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 17:10:52 2026

@author: tiffa
"""


import tifffile as tiff
import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# pred = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\Prediction\test\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_prediction.tif')
# orig = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79.tif')
# labels = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_labels.tif')
# 
# print("Prediction shape:", pred.shape)  # (Z, C, X, Y)
# print("Original shape:", orig.shape)
# 
# # Get the possibility of being the vessel. channel=1，shape turns into (Z, X, Y)
# pred_vessel = pred[:, 1, :, :]
# 
# z = pred.shape[0] // 2
# 
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# axes[0].imshow(orig[z], cmap='gray')
# axes[0].set_title(f'Original (z={z})')
# axes[1].imshow(labels[z], cmap='gray')
# axes[1].set_title(f'Ground truth (z={z})')
# axes[2].imshow(pred_vessel[z], cmap='hot', vmin=0, vmax=1)
# axes[2].set_title(f'Prediction (z={z})')
# plt.tight_layout()
# plt.show()
# =============================================================================

# =============================================================================
# skel = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\Prediction\test\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_prediction_skeleton.tif')
# print("Skeleton shape:", skel.shape)
# 
# s = skel.shape[0] // 2
# fig, axes = plt.subplots(1, 2, figsize=(10, 5))
# axes[0].imshow(labels[s], cmap='gray')
# axes[0].set_title('Ground truth')
# axes[1].imshow(skel[s], cmap='hot')
# axes[1].set_title(f'Skeleton prediction (s={s})')
# plt.tight_layout()
# plt.show()
# =============================================================================

skel = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\Prediction\test\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_prediction_skeleton.tif')
pred = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\Prediction\test\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_prediction.tif')
orig = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79.tif')
labels = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_labels.tif')

print("Prediction shape:", pred.shape)  # (Z, C, X, Y)
print("Original shape:", orig.shape)

# Get the possibility of being the vessel. channel=1，shape turns into (Z, X, Y)
# pred_vessel = pred[:, 1, :, :]

z = pred.shape[0] // 2
s = skel.shape[0] // 2
skel_inverted = skel[s].max() - skel[s]
print (skel.max(), skel.min())

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
axes[0].imshow(orig[z], cmap='gray')
axes[0].set_title(f'Original (z={z})')
axes[1].imshow(labels[z], cmap='gray')
axes[1].set_title(f'Ground truth (z={z})')
axes[2].imshow(pred[z], cmap='hot', vmin=0, vmax=1)
axes[2].set_title(f'Prediction (z={z})')
axes[3].imshow(skel[s], cmap='hot')
axes[3].set_title(f'Skeleton prediction (s={s})')
plt.tight_layout()
plt.show()

# =============================================================================
# import tifffile as tiff
# import numpy as np
# 
# pred = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\Prediction\test\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_prediction.tif')
# labels = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_labels.tif')
# 
# print("Prediction shape:", pred.shape)
# print("Prediction min:", pred.min(), "max:", pred.max())
# 
# # If it's softmax output（have channel）
# if pred.ndim == 4:
#     pred_vessel = pred[..., 1]  # channel 1 = vessel
# else:
#     pred_vessel = pred
# 
# # Turn into binary by set the threshold in 0.5
# pred_binary = (pred_vessel > 0.5).astype(np.float32)
# labels_binary = (labels > 0).astype(np.float32)
# 
# # 計算 DICE
# intersection = np.sum(pred_binary * labels_binary)
# dice = 2 * intersection / (np.sum(pred_binary) + np.sum(labels_binary))
# print(f"DICE Score: {dice:.4f}")
# 
# # Calculate Recall & Precision
# recall = intersection / np.sum(labels_binary)
# precision = intersection / np.sum(pred_binary)
# print(f"Recall: {recall:.4f}")
# print(f"Precision: {precision:.4f}")
# =============================================================================

# =============================================================================
# import matplotlib.pyplot as plt
# import tifffile as tiff
# import numpy as np
# 
# 
# orig = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79.tif')
# labels = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\2Photon\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_labels.tif')
# pred = tiff.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\Prediction\test\2Photon_murineOlfactoryBulbLectin_subvolume500x500x79_prediction.tif')
# 
# z = 39
# pred_binary = (pred[z] > 0.5).astype(np.float32)
# labels_binary = (labels[z] > 0).astype(np.float32)
# 
# # Find the False Positive position
# false_positive = pred_binary - labels_binary
# false_positive = np.clip(false_positive, 0, 1)
# 
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# axes[0].imshow(orig[z], cmap='gray')
# axes[0].set_title('Original')
# axes[1].imshow(labels_binary, cmap='gray')
# axes[1].set_title('Ground truth')
# axes[2].imshow(false_positive, cmap='hot')
# axes[2].set_title('False Positives (pred=1, GT=0)')
# plt.tight_layout()
# plt.show()
# =============================================================================
