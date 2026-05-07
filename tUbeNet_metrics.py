# -*- coding: utf-8 -*-
"""tUbeNet 3D 
U-Net based CNN for vessel segmentation

Developed by Natalie Holroyd (UCL)
"""
#Import libraries
from functools import partial

# import tensor flow
import tensorflow as tf

#Import numpy and ndimage 
import numpy as np
from scipy import ndimage

# set backend and dim ordering
K=tf.keras.backend
K.set_image_data_format('channels_last')


# Debug
import traceback

_original_add = tf.add
def _debug_add(a, b, **kwargs):
    try:
        return _original_add(a, b, **kwargs)
    except Exception as e:
        print(f"ADD FAILED: {getattr(a,'shape','?')} vs {getattr(b,'shape','?')}")
        traceback.print_stack(limit=8)
        raise
tf.add = _debug_add

# Global step counter and logging frequency
_global_step = tf.Variable(0, trainable=False, dtype=tf.int64)
_log_every_n_steps = 50

tf.summary.record_if(lambda: _global_step % _log_every_n_steps == 0)

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
"""Custom metrics"""
# Use when y_true/ y_pred are keras tensors - for passing to model
def precision(y_true, y_pred, pos_class=1):
    true_positives = K.sum(K.round(K.clip(y_true[...,pos_class] * y_pred[...,pos_class], 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred[...,pos_class], 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    return precision

def recall(y_true, y_pred, pos_class=1):
    true_positives = K.sum(K.round(K.clip(y_true[...,pos_class] * y_pred[...,pos_class], 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true[...,pos_class], 0, 1)))
    recall = true_positives / (possible_positives + K.epsilon())
    return recall

def dice(y_true, y_pred, pos_class=1, smooth=1e-6):
    y_pred = tf.cast(y_pred, tf.float32) # Change tensor dtype 
    y_true = tf.cast(y_true, tf.float32)
    P = precision(y_true, y_pred, pos_class=pos_class)
    R = recall(y_true, y_pred, pos_class=pos_class)
    dice = (2*(P*R)+smooth)/(P+R+smooth)
    return dice

def softDice(y_true, y_pred, smooth=1e-6, ignore_background=False):
    "Calculates DICE score for each class using softmax probabilities (not thresholded)"
    axes = tuple(range(len(y_pred.shape)-1)) #reduce along all axes except class
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes) # True positives
    denominator = tf.reduce_sum(y_true + y_pred, axis=axes) # 2xTP + FP + FN
    dice = (2*intersection+smooth)/(denominator+smooth)
    
    if ignore_background:
        dice = dice[..., 1:]  # Exclude background class (index 0)
    
    return dice

def skeleton_dice(y_true, y_pred, smooth=1e-6):
    """Calculates DICE score for skeleton prediction from sigmoid output"""
    y_pred = tf.cast(y_pred, tf.float32) # Change tensor dtype 
    y_true = tf.cast(y_true, tf.float32)
    
    intersection = tf.reduce_sum(y_true * y_pred) # True positives
    denominator = tf.reduce_sum(y_true + y_pred) # 2xTP + FP + FN
    dice = (2*intersection+smooth)/(denominator+smooth)
    return dice

class MacroDice(tf.keras.metrics.Metric):
    """
    Macro-averaged DICE metric for mulit-class segmentation.
    
    Inputs:
      - y_true one-hot encoded (B, ..., C)
      - y_pred probabilities (softmax) (B, ..., C)
    
    ignore_background=True means DICE score for backgorund class (0) will not be included in average.
    """
    def __init__(self, n_classes, ignore_background=False, smooth=1e-6, name='macro_dice', **kwargs):
        super().__init__(name=name, **kwargs)
        self.n_classes = n_classes
        self.ignore_background = ignore_background
        self.smooth = smooth
        
        if ignore_background:
            self.class_ids = tf.range(1, n_classes)
        else:
            self.class_ids = tf.range(0, n_classes)
        
        # Accumulators
        self.intersection = self.add_weight(
            name="intersection",
            shape=(n_classes,),
            initializer="zeros"
        )
        self.denominator = self.add_weight(
            name="denominator",
            shape=(n_classes,),
            initializer="zeros"
        )
            
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Calculated per batch
        y_pred = tf.cast(y_pred, tf.float32) # Change tensor dtype 
        y_true = tf.cast(y_true, tf.float32)
        
        # Set axes over which to sum (exclude class axis)
        axes = tuple(range(len(y_pred.shape)-1))
        
        # Calc soft intersection and sum
        # Use softmax prob rather than predicted label to smooth results 
        intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
        denominator = tf.reduce_sum(y_true + y_pred, axis=axes)
        
        self.intersection.assign_add(intersection)
        self.denominator.assign_add(denominator)
    
    def result(self):
        # Calculated per epoch
        dice_per_class = (2.0 * self.intersection + self.smooth)/ (self.denominator + self.smooth)
        dice_included = tf.gather(dice_per_class, self.class_ids)
        
        result = tf.reduce_mean(dice_included)
        # tf.print("MacroDice result shape:", tf.shape(result))
        
        # Mean DICE across included classes 
        return tf.reduce_mean(dice_included)
    
    def reset_states(self):
        # Reset at start of epoch
        self.intersection.assign(tf.zeros_like(self.intersection))
        self.denominator.assign(tf.zeros_like(self.denominator))

#-----------------------------------------------------------------------------------------------------------------------
"""Custom Losses"""
def weighted_crossentropy(y_true, y_pred, weights):
	"""Custom loss function - weighted to address class imbalance"""
	weights = tf.convert_to_tensor(weights, dtype=y_pred.dtype)
	weights = tf.reshape(weights, [1, 1, 1, 1, -1]) #reshape to match num dims in y_true

	# Create per-voxel weight mask
	weight_mask = y_true * weights
	weight_mask = tf.reduce_sum(weight_mask, axis=-1)
    
	return tf.keras.losses.categorical_crossentropy(y_true, y_pred,) * weight_mask

def diceCELoss(y_true, y_pred, ignore_background=False, smooth=1e-6):    
    """Custom loss function - calculates categorical crossentropy and mean soft dice across all classes"""   
    y_pred = tf.cast(y_pred, tf.float32) # Change tensor dtype 
    y_true = tf.cast(y_true, tf.float32)
    
    CE = tf.keras.losses.categorical_crossentropy(y_true, y_pred)

    dice_classwise = softDice(y_true, y_pred, smooth=smooth, ignore_background=ignore_background)
    meanDice = tf.reduce_mean(dice_classwise)

    dice_CE = (CE + (1-meanDice))/2
    return dice_CE

def diceBCELoss(y_true, y_pred, smooth=1e-6): 
    """Custom loss function - calculates binary crossentropy and soft dice""" 
    # tf.print("diceBCELoss called! y_true shape:", tf.shape(y_true))
    BCE = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice_loss = 1-dice(y_true, y_pred, smooth=smooth)
    dice_BCE = (BCE + dice_loss)/2
    # dice_BCE = tf.expand_dims(dice_BCE, axis=-1)
    # tf.print(tf.shape(dice_BCE))
    return tf.reduce_mean(dice_BCE)

def skeletonLoss(y_true, y_pred, smooth=1e-6):    
# =============================================================================
#     """Check the shape"""
#     tf.print("skeletonLoss INPUT y_true shape:", tf.shape(y_true))
#     tf.print("skeletonLoss INPUT y_pred shape:", tf.shape(y_pred))
# =============================================================================
    """Custom loss function combining MSE and 'soft dice' between sigmoid skeleton prediction and distance field of skeleton."""
    MSE=tf.keras.losses.mse(y_true, y_pred)
    MSE = tf.reduce_mean(tf.square(y_true - y_pred))
    # print (MSE)

    """Notes on soft dice score rationale: 
    'Soft' dice is calculated between skeleton distance field and sigmoid skeleton prediction (0-1) to provide a smooth output.
    Both are masked to remove values below 0.5, which correspond to voxels >~2 voxels from the skeleton in the distance field. 
    This avoids the issue of low value predictions adding to a high cumulative 'false positive' rate far from the skeleton.
    E.g. if background voxels in the prediciton all have values ~0.1 this would sum to a high soft FP count
    despite not being considered 'positive' predictions when thresholded. Due to the sparsity of skeleton voxels, this is essential
    to provide a meaningful measure of skeleton similarity not dominated by the large number of background voxels."""
    # Mask to remove values below 0.5
    y_mask = tf.math.greater(y_true, tf.constant(0.5, dtype=y_true.dtype))
    y_masked = tf.math.multiply(y_true, tf.cast(y_mask, tf.float32))

    y_pred_mask = tf.greater(y_pred, tf.constant(0.5, dtype=y_pred.dtype))
    y_pred_masked = tf.math.multiply(y_pred, tf.cast(y_pred_mask, tf.float32))

    # Calculate DICE score between masked skeleton prediction and masked skeleton distance field
    intersection = tf.reduce_sum(y_masked * y_pred_masked) # True positives
    denominator = tf.reduce_sum(y_masked + y_pred_masked) # 2xTP + FP + FN
    dice = (2*intersection+smooth)/(denominator+smooth)
    print (dice)
    
    """Max thickness calculation"""
# =============================================================================
#     # Transform y_pred in binary
#     binary_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
#     
#     # Transfrom in numpy for scipy 
#     pred_np = binary_pred.numpy()
#     
#     # Distance Transform： Every white pixel to the closest black pixel
#     dist = ndimage.distance_transform_edt(pred_np)
#     
#     # Make the maximum distance(dist) a tf used constant
#     max_thickness = tf.constant(dist.max(), dtype=tf.float32)
#     # print (max_thickness)
# =============================================================================

# =============================================================================
#     binary_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
#     
#     mask = binary_pred
#     max_thickness_val = 0  # Python variable
#     
#     for i in range(1, 16):
#         eroded = -tf.nn.max_pool3d(-mask,
#             ksize=[1,3,1,1,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = -tf.nn.max_pool3d(-eroded,
#             ksize=[1,1,3,1,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = -tf.nn.max_pool3d(-eroded,
#             ksize=[1,1,1,3,1], strides=[1,1,1,1,1], padding='SAME')
#         
#         eroded = tf.round(eroded)
#         eroded = tf.cast(tf.greater(eroded, 0.5), tf.float32)
#         
#         remaining = tf.reduce_sum(eroded).numpy()
#         
#         if remaining > 0:
#             max_thickness_val = i
#         mask = eroded
#     
#     max_thickness = tf.constant(float(max_thickness_val), dtype=tf.float32)
#     print(max_thickness)
# =============================================================================
    
# =============================================================================
#     # max_thickness: Pure TF erosion approximation 
#     binary_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
#     while len(binary_pred.shape) < 5:
#         binary_pred = tf.expand_dims(binary_pred, axis=0)
#     mask = binary_pred
#     max_thickness = tf.constant(0.0)
#     has_voxels = tf.constant(1.0)
#     for i in range(1, 16):
#         eroded = -tf.nn.max_pool3d(-mask, ksize=[1,3,1,1,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = -tf.nn.max_pool3d(-eroded, ksize=[1,1,3,1,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = -tf.nn.max_pool3d(-eroded, ksize=[1,1,1,3,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = tf.cast(tf.greater(tf.round(eroded), 0.5), tf.float32)
#         remaining = tf.reduce_sum(eroded)
#         has_voxels = has_voxels * tf.cast(remaining > 0, tf.float32)
#         max_thickness = max_thickness + has_voxels
#         mask = eroded
#     print(max_thickness)
# =============================================================================
    
# =============================================================================
#     binary_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
#     dist = tf_distance_transform(binary_pred)
#     max_thickness = tf.reduce_max(dist)
# =============================================================================

    max_thickness = tf_soft_distance_transform(y_pred, smooth=1e-6)

# =============================================================================
#     tf.print("MSE shape:", tf.shape(MSE))
#     tf.print("dice shape:", tf.shape(dice))
#     tf.print("1-dice shape:", tf.shape(1-dice))
# =============================================================================
    
    
# =============================================================================
#     max_thickness = tf.py_function(compute_max_thickness, [y_pred], tf.float32)
#     max_thickness.set_shape(()) 
# =============================================================================
    # tf.print("max thickness shape:", tf.shape(max_thickness))

    # Weight losses - balance between MSE and DICE
    # MSE is a typically ~2 orders of magnitude smaller than (1-dice)so weighting is higher
    w_mse = 1.5
    w_dice = 0.75
    w_thickness = 0.5
    
    # Calculate the weighted value of each factor
    mse_term = w_mse * MSE
    dice_term = w_dice * (1 - dice)
    thickness_term = w_thickness * max_thickness
    skelDice_MSE_thick = mse_term + dice_term + thickness_term

    # Calculate proportion （Avoid dividing by zero）
    total_safe = skelDice_MSE_thick + smooth
    mse_proportion = mse_term / total_safe
    dice_proportion = dice_term / total_safe
    thickness_proportion = thickness_term / total_safe

    # Record the raw value
    tf.summary.scalar('skeleton/MSE_raw', MSE, step=_global_step)
    tf.summary.scalar('skeleton/dice_raw', dice, step=_global_step)
    tf.summary.scalar('skeleton/thickness_raw', max_thickness, step=_global_step)

    # Record the weighted value
    tf.summary.scalar('skeleton/MSE_weighted', mse_term, step=_global_step)
    tf.summary.scalar('skeleton/dice_weighted', dice_term, step=_global_step)
    tf.summary.scalar('skeleton/thickness_weighted', thickness_term, step=_global_step)

    # Record proportion （0~1，sum = 1）
    tf.summary.scalar('skeleton_proportion/MSE_%', mse_proportion, step=_global_step)
    tf.summary.scalar('skeleton_proportion/dice_%', dice_proportion, step=_global_step)
    tf.summary.scalar('skeleton_proportion/thickness_%', thickness_proportion, step=_global_step)
    
    _global_step.assign_add(1)
    
    tf.print("Raw MSE:", (MSE), "MSE:", (mse_term))
    tf.print("Raw dice:", (1-dice), "dice:", (dice_term))
    tf.print("Raw Thickness:", (max_thickness), "Thickness:", (thickness_term))

    skelDice_MSE_thick = mse_term + dice_term + thickness_term
# =============================================================================
#     Loss_1 = w_mse * MSE 
#     Loss_2_val = (w_dice*(1-dice) + 
#           w_thickness * max_thickness)
#     
#     Loss_2 = tf.fill(tf.shape(MSE), Loss_2_val)        
#     
#     tf.print("Loss_1 shape:", tf.shape(Loss_1))
#     tf.print("Loss_2 shape:", tf.shape(Loss_2))
#                 
#     skelDice_MSE = Loss_1 + Loss_2
#     skelDice_MSE = tf.expand_dims(skelDice_MSE, axis=-1)
# =============================================================================
# =============================================================================
#     skelDice_MSE = tf.broadcast_to(
#         tf.reshape(skelDice_MSE, [1,1,1,1]),
#         tf.shape(MSE)
#     )
# =============================================================================
    # tf.print("skelDice_MSE shape:", tf.shape(skelDice_MSE))
    
    return tf.reduce_mean(skelDice_MSE_thick)

def compute_max_thickness(y_pred):
    binary_pred = tf.cast(tf.greater(y_pred, 0.5), tf.float32)
# =============================================================================
#     while len(binary_pred.shape) < 5:
#         binary_pred = tf.expand_dims(binary_pred, axis=0)
#     mask = binary_pred
#     max_thickness_val = 0
#     for i in range(1, 16):
#         eroded = -tf.nn.max_pool3d(-mask,
#             ksize=[1,3,1,1,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = -tf.nn.max_pool3d(-eroded,
#             ksize=[1,1,3,1,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = -tf.nn.max_pool3d(-eroded,
#             ksize=[1,1,1,3,1], strides=[1,1,1,1,1], padding='SAME')
#         eroded = tf.round(eroded)
#         eroded = tf.cast(tf.greater(eroded, 0.5), tf.float32)
#         remaining = tf.reduce_sum(eroded).numpy()
#         if remaining > 0:
#             max_thickness_val = i
#         mask = eroded
# =============================================================================
    max_thickness_val = 0
    
    #Transfrom in numpy for scipy 
    pred_np = binary_pred.numpy()
    
    # Distance Transform： Every white pixel to the closest black pixel
    dist = ndimage.distance_transform_edt(pred_np)
    
    # Make the maximum distance(dist) a tf used constant
    max_thickness_val = tf.constant(dist.max(), dtype=tf.float32)

    return tf.constant(float(max_thickness_val), dtype=tf.float32)

# =============================================================================
# def skeleton_rmse(y_true, y_pred):
#     """Wrapper for RMSE that returns scalar for skeleton output"""
#     mse = tf.keras.losses.mse(y_true, y_pred)
#     tf.print("skeleton_rmse mse shape:", tf.shape(mse))
#     result = tf.sqrt(tf.reduce_mean(mse))
#     tf.print("skeleton_rmse result shape:", tf.shape(result))
#     return result
# =============================================================================

class SkeletonRMSE(tf.keras.metrics.Metric):
    def __init__(self, name='skeleton_rmse', **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        mse = tf.keras.losses.mse(y_true, y_pred)
        rmse = tf.sqrt(tf.reduce_mean(mse))
        self.total.assign_add(rmse)
        self.count.assign_add(1.0)
    
    def result(self):
        return self.total / self.count
    
    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)
        
def tf_distance_transform(binary_mask):
    """
    Approximate Euclidean Distance Transform，Pure TF.
    binary_mask: tensor of 0/1  tensor，1 = blood vessel
    return： The shortest distance from the vessel to background
    """
    # Ensure 5D
    mask = tf.cast(binary_mask, tf.float32)
    while len(mask.shape) < 5:
        mask = tf.expand_dims(mask, axis=0)
    
    # dilation form the background to vessel，Record the distance for every layer
    background = 1.0 - mask  # background = 1
    distance = tf.zeros_like(mask)
    
    frontier = background  # start from background
    
    for i in range(1, 20):  # 20 pixel maximum
        # Dilation： frontier dilate a layer
        dilated = -tf.nn.max_pool3d(-frontier,
            ksize=[1,3,3,3,1], strides=[1,1,1,1,1], padding='SAME')
        dilated = tf.cast(tf.greater(dilated, 0.5), tf.float32)
        
        # New dilation area = the distance of the layer is i
        new_layer = dilated * mask * tf.cast(tf.equal(distance, 0), tf.float32)
        distance = distance + new_layer * float(i)
        
        frontier = dilated
    
    return distance

def tf_soft_distance_transform(y_pred, smooth=1e-6):
    """
    Soft EDT approximation，return float max_thickness
    """
    # Directly use the sigmoid output without threshold
    # y_pred value is 0~1 already 
    # cut the gradiant when input
    y_pred_stopped = tf.stop_gradient(y_pred)
    mask = tf.cast(y_pred_stopped, tf.float32)
    
    # Ensure 5D
    while len(mask.shape) < 5:
        mask = tf.expand_dims(mask, axis=0)
    
    # Soft erosion：Keep the continuous value，not turned into binary
    accumulated_distance = tf.zeros_like(mask)
    current_mask = mask
    
    for i in range(1, 10):
        # min pooling（= soft erosion）
        # use -max_pool(-x) to get the min
        eroded = -tf.nn.max_pool3d(-current_mask,
            ksize=[1,3,1,1,1], strides=[1,1,1,1,1], padding='SAME')
        eroded = -tf.nn.max_pool3d(-eroded,
            ksize=[1,1,3,1,1], strides=[1,1,1,1,1], padding='SAME')
        eroded = -tf.nn.max_pool3d(-eroded,
            ksize=[1,1,1,3,1], strides=[1,1,1,1,1], padding='SAME')
        
        # The newly eroded part in this layer = previous layer - current layer
        # The distance of this part = i (how many erosion steps it survived)
        # e.g. the higher the value, the further from the background
        new_layer = current_mask - eroded
        accumulated_distance = accumulated_distance + new_layer * float(i)
        
        current_mask = eroded
    
    # max_thickness = the maximum value in the distance field
    max_thickness = tf.reduce_max(accumulated_distance)
    return max_thickness