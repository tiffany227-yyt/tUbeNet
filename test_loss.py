# -*- coding: utf-8 -*-
"""
Created on Thu Apr 15 15:13:25 2026

@author: tiffa
"""

# =============================================================================
# import tensorflow as tf
# import numpy as np
# import tUbeNet_metrics
# 
# # make up data for test
# y_true = tf.constant(np.random.rand(1, 64, 64, 64, 1).astype(np.float32))
# y_pred = tf.constant(np.random.rand(1, 64, 64, 64, 1).astype(np.float32))
# 
# # test
# loss_val = tUbeNet_metrics.skeletonLoss(y_true, y_pred)
# print(tf.reduce_mean(loss_val).numpy())
# 
# # print(f"Loss: {loss_val.numpy()}")
# print(tUbeNet_metrics.__file__)
# 
# =============================================================================


import tensorflow as tf
import numpy as np
from skimage import io
import tUbeNet_metrics

# Read segmented TIF
seg = io.imread(r'C:\Users\tiffa\OneDrive\Apps\GitHub\tUbeNet\data\\OCTA\OCTA-Labels.tif')
print("original shape:", seg.shape)

# Convert to float32，normalize between 0-1
seg = seg.astype(np.float32)
seg = seg / seg.max()

# add batch and channel dimension，become (1, z, y, x, 1)
seg = seg[np.newaxis, ..., np.newaxis]
print("processed shape:", seg.shape)

# =============================================================================
# # transform in tensor
# y_true = tf.constant(seg)
# y_pred = tf.constant(seg)  
# =============================================================================

tUbeNet_metrics.skeletonLoss(seg, seg, smooth=1e-6)

# Report in test_loss.py 
from scipy.ndimage import distance_transform_edt

seg_np = seg[0, :, :, :, 0]  # get 3D array back

# use scipy for real distance transform   
dist = distance_transform_edt(seg_np)
print("scipy max_thickness:", dist.max())
print("scipy mean thickness:", dist[dist>0].mean())

# To see the distribution of vessel
import numpy as np
dist_vals = dist[dist > 0]
print("thickness distribution:")
print("  Below 1px :", np.sum(dist_vals < 1))
print("  1-2px:", np.sum((dist_vals >= 1) & (dist_vals < 2)))
print("  2-3px:", np.sum((dist_vals >= 2) & (dist_vals < 3)))
print("  More than 3px:", np.sum(dist_vals >= 3))

# test
loss_val = tUbeNet_metrics.skeletonLoss(seg, seg)   # Use the same image, Dice should close to 1
print(f"Loss: {tf.reduce_mean(loss_val).numpy()}")