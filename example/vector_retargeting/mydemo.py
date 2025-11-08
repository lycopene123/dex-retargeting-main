import torch
import cv2
import numpy as np
from handmocap.hand_mocap_api import HandMocap

# 设置路径
checkpoint_path = r'/home/keyan/workplace/frankmocap/extra_data/hand_module/pretrained_weights/pose_shape_best.pth'  # 模型权重路径
smpl_dir = r"/home/keyan/workplace/frankmocap/extra_data/hand_module/"  # SMPLX 模型文件路径
img_original_bgr = cv2.imread(r"/home/keyan/workplace/frankmocap/scripts/hand.jpg")  # 读取输入图像

# 初始化 HandMocap 实例，并加载模型权重
hand_mocap = HandMocap(regressor_checkpoint=checkpoint_path, smpl_dir=smpl_dir, device=torch.device('cuda'))

# 假设整个图像都是手部区域，指定边界框
img_h, img_w = img_original_bgr.shape[:2]
hand_bbox_list = [dict(right_hand=np.array([0, 0, img_w, img_h]))]  # 假设为右手

# 调用 regress 方法进行手部姿态回归
pred_output_list = hand_mocap.regress(img_original_bgr, hand_bbox_list, add_margin=False)

# 提取右手的姿态参数
for pred_output in pred_output_list:
    if pred_output is not None:
        right_hand_pose = pred_output['right_hand']['pred_hand_pose'] if pred_output['right_hand'] is not None else None
        print("Right Hand Pose: ", right_hand_pose)
        print(right_hand_pose.shape)
