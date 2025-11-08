import torch
import cv2
import numpy as np
from handmocap.hand_mocap_api import HandMocap
import numpy as np
from typing import Optional, Union
import torch

from manotorch.anchorlayer import AnchorLayer
from manotorch.axislayer import AxisLayerFK
from manotorch.manolayer import ManoLayer, MANOOutput


class ManoRetargeter:
    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None):
        self.mano_layer = ManoLayer(
            rot_mode="axisang",
            use_pca=False,
            side="right",
            center_idx=None,
            mano_assets_root=r"/home/keyan/workplace/mano",  #change this to your user
            flat_hand_mean=False,
        )
        self.axis_layer = AxisLayerFK(mano_assets_root=r"/home/keyan/workplace/mano") #change this to your user         
    def mano_retarget(self, joint_pose, shape_params):
        mano_results: MANOOutput = self.mano_layer(joint_pose, shape_params)
        T_g_p = mano_results.transforms_abs  # (B, 16, 4, 4)
        T_g_a, R, ee = self.axis_layer(T_g_p)  # ee (B, 16, 3)  this is anatomy aligned euler angle
        ee = ee.flatten().tolist()
        output = self._get_poses(ee)
        return output
    #  transform order of right hand
        #         15-14-13-\
        #                   \
        #    3-- 2 -- 1 -----0   
        #   6 -- 5 -- 4 ----/
        #   12 - 11 - 10 --/
        #    9-- 8 -- 7 --/
        '''
        This takes the euler angles from the axis_layer outputs and maps them directly to the 16 joint angles in the LEAP Hand by extracting the right component of the euler.
        '''
    def _get_poses(self, finger_joints):
        finger_joints = np.reshape(finger_joints, (16, 3)) 
 
        finger_mcp_id = [1, 4, 10]#,7]  ##this is not a bug, 7,8,9 is pinky which we ignore
        finger_pip_id = [2, 5, 11]#, 8]
        finger_dip_id = [3, 6, 12]#, 9]

        ee_mcps = finger_joints[finger_mcp_id]  # shape (4, 3)
        ee_pips = finger_joints[finger_pip_id]  # shape (4, 3)
        ee_dips = finger_joints[finger_dip_id]  # shape (4, 3)

        joint_mcp_side = -ee_mcps[:,1] #shape (4)
        joint_mcp_forward = ee_mcps[:,2] #shape (4)
        joint_pip = ee_pips[:,2] #shape (4)
        joint_dip = ee_dips[:,2] #shape (4)

        thumb_cmc_side = finger_joints[13:14,1] #shape (1)
        thumb_cmc_forward = finger_joints[13:14,2] #shape (1)
        thumb_mcp = finger_joints[14:15,2]  #shape (1)
        thumb_ip = finger_joints[15:,2]  #shape (1)
        output = []
        for i in range(0,3):
            output +=  [joint_mcp_side[i],joint_mcp_forward[i], joint_pip[i], joint_dip[i]]
        output += [thumb_cmc_side[0], thumb_cmc_forward[0], thumb_mcp[0], thumb_ip[0]]
        return output





checkpoint_path = r'/home/keyan/workplace/frankmocap/extra_data/hand_module/pretrained_weights/pose_shape_best.pth' 
smpl_dir = r"/home/keyan/workplace/frankmocap/extra_data/hand_module/"  
img_original_bgr = cv2.imread(r"/home/keyan/workplace/frankmocap/scripts/hand.jpg") 


hand_mocap = HandMocap(regressor_checkpoint=checkpoint_path, smpl_dir=smpl_dir, device=torch.device('cuda'))


img_h, img_w = img_original_bgr.shape[:2]
hand_bbox_list = [dict(right_hand=np.array([0, 0, img_w, img_h]))]  


pred_output_list = hand_mocap.regress(img_original_bgr, hand_bbox_list, add_margin=False)

right_hand_pose = None
for pred_output in pred_output_list:
    if pred_output is not None:
        right_hand_pose = pred_output['right_hand']['pred_hand_pose'] if pred_output['right_hand'] is not None else None
        print("Right Hand Pose: ", right_hand_pose)
        print(right_hand_pose.shape)
print("start retargeting...")



right_hand_pose = right_hand_pose.reshape(-1)

mano_retargeter = ManoRetargeter()
mano_grasp = np.concatenate((right_hand_pose, np.zeros(10)))  ##Replace this with the 58 dimensional MANO you want
joint_pose = mano_grasp[0:48] ##First 48 is the joint params
shape_params = mano_grasp[48:58] ##last 10 is the shape params
#You can also do this in a batch, but I don't in this example.

joint_pose = joint_pose.reshape(1, 48)  

shape_params = shape_params.reshape(1, 10)  
joint_pose = torch.tensor(joint_pose, dtype=torch.float32)


shape_params = torch.tensor(shape_params, dtype=torch.float32)
leap_hand_output = mano_retargeter.mano_retarget(joint_pose, shape_params)
print(leap_hand_output)
print(len(leap_hand_output))
