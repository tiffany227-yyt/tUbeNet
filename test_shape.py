# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 13:55:36 2026

@author: tiffa
"""

# =============================================================================
# import os
# os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
# import tensorflow as tf
# import numpy as np
# from model import tUbeNet
# from tUbeNet_metrics import MacroDice
# 
# tubenet = tUbeNet(n_classes=2, input_dims=(32,64,64), dual_output=True)
# metrics_list = [[MacroDice(2, ignore_background=True)], ['root_mean_squared_error', MacroDice(2, ignore_background=True)]]
# model = tubenet.create(loss='DICE BCE', metrics=metrics_list)
# 
# y_mask = tf.constant(np.random.rand(2,32,64,64,2).astype(np.float32))
# y_skel = tf.constant(np.random.rand(2,32,64,64,1).astype(np.float32))
# x = tf.constant(np.random.rand(2,32,64,64,1).astype(np.float32))
# 
# result = model.train_on_batch(x, [y_mask, y_skel])
# print('train_on_batch result:', result)
# =============================================================================

import keras
import inspect
from keras.src.trainers import trainer

src = inspect.getsource(keras.src.losses.loss)
print(src[:3000])

src_n = inspect.getsource(trainer.Trainer._compute_loss)
print(src_n)