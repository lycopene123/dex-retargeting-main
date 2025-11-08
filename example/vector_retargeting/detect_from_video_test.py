import pickle
from pathlib import Path
from handmocap.hand_mocap_api import HandMocap
import cv2
import tqdm
import tyro

from dex_retargeting.constants import RobotName, RetargetingType, HandType, get_default_config_path
from dex_retargeting.retargeting_config import RetargetingConfig
from dex_retargeting.seq_retarget import SeqRetargeting
#from single_hand_detector import SingleHandDetector

from manotorch.anchorlayer import AnchorLayer
from manotorch.axislayer import AxisLayerFK
from manotorch.manolayer import ManoLayer, MANOOutput

import numpy as np
from typing import Optional, Union
import torch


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

def retarget_video(retargeting: SeqRetargeting, video_path: str, output_path: str, config_path: str):
    cap = cv2.VideoCapture(video_path)
    checkpoint_path = r'/home/keyan/workplace/frankmocap/extra_data/hand_module/pretrained_weights/pose_shape_best.pth' 
    smpl_dir = r"/home/keyan/workplace/frankmocap/extra_data/hand_module/"  

    hand_mocap = HandMocap(regressor_checkpoint=checkpoint_path, smpl_dir=smpl_dir, device=torch.device('cuda'))
    data = []

    if not cap.isOpened():
        print("Error: Could not open video file.")
    else:
        #detector = SingleHandDetector(hand_type="Right", selfie=False)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        with tqdm.tqdm(total=length) as pbar:
            while cap.isOpened():
                ret, frame = cap.read()

                if not ret:
                    break

                rgb = frame[..., ::-1]
                #num_box, joint_pos, keypoint_2d, mediapipe_wrist_rot = detector.detect(rgb)

                retargeting_type = retargeting.optimizer.retargeting_type

                
                # indices = retargeting.optimizer.target_link_human_indices
                # if retargeting_type == "POSITION":
                #     indices = indices
                #     #ref_value = joint_pos[indices, :]
                # else:
                #     origin_indices = indices[0, :]
                #     task_indices = indices[1, :]
                #     #ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]



                # use mano to get qpos
                


                img_h, img_w = rgb.shape[:2]
                hand_bbox_list = [dict(right_hand=np.array([0, 0, img_w, img_h]))]  


                pred_output_list = hand_mocap.regress(rgb, hand_bbox_list, add_margin=False)

                right_hand_pose = None
                for pred_output in pred_output_list: 
                    if pred_output is not None:
                        right_hand_pose = pred_output['right_hand']['pred_hand_pose'] if pred_output['right_hand'] is not None else None
                        # print("Right Hand Pose: ", right_hand_pose)s
                        # print(right_hand_pose.shape)
                # print("start retargeting...")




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
                # print(leap_hand_output)
                

                qpos=np.array(leap_hand_output)
                #qpos = retargeting.retarget(ref_value)

                data.append(qpos)

                meta_data = dict(
                    config_path=config_path,
                    dof=len(retargeting.optimizer.robot.dof_joint_names),
                    joint_names=retargeting.optimizer.robot.dof_joint_names,
                )

                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                with output_path.open("wb") as f:
                    pickle.dump(dict(data=data, meta_data=meta_data), f)
                pbar.update(1)

        #retargeting.verbose()
        cap.release()
        cv2.destroyAllWindows()


def main(
    robot_name: RobotName, video_path: str, output_path: str, retargeting_type: RetargetingType, hand_type: HandType
):
    """
    Detects the human hand pose from a video and translates the human pose trajectory into a robot pose trajectory.

    Args:
        robot_name: The identifier for the robot. This should match one of the default supported robots.
        video_path: The file path for the input video in .mp4 format.
        output_path: The file path for the output data in .pickle format.
        retargeting_type: The type of retargeting, each type corresponds to a different retargeting algorithm.
        hand_type: Specifies which hand is being tracked, either left or right.
            Please note that retargeting is specific to the same type of hand: a left robot hand can only be retargeted
            to another left robot hand, and the same applies for the right hand.
    """

    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).absolute().parent.parent.parent / "assets" / "robots" / "hands"
    RetargetingConfig.set_default_urdf_dir(str(robot_dir))
    retargeting = RetargetingConfig.load_from_file(config_path).build()
    retarget_video(retargeting, video_path, output_path, str(config_path))


if __name__ == "__main__":
    tyro.cli(main)
