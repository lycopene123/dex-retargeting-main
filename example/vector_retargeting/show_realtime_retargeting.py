import multiprocessing
import time
from pathlib import Path
from queue import Empty
from typing import Optional
from handmocap.hand_mocap_api import HandMocap
#import mano_test
import datetime
import pyrealsense2 as rs

import cv2
import numpy as np
import sapien
import tyro
from loguru import logger
from sapien.asset import create_dome_envmap
from sapien.utils import Viewer

from dex_retargeting.constants import RobotName, RetargetingType, HandType, get_default_config_path
from dex_retargeting.retargeting_config import RetargetingConfig
from single_hand_detector import SingleHandDetector

# from mano import MANO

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
# import sys
# sys.path.append('/home/keyan/workplace/frankmocap')
# sys.path.append('/home/keyan/workplace/frankmocap')
# import mano_test 
# from handmocap.hand_mocap_api import HandMocap

def start_retargeting(queue: multiprocessing.Queue, robot_dir: str, config_path: str):
    RetargetingConfig.set_default_urdf_dir(str(robot_dir))
    logger.info(f"Start retargeting with config {config_path}")
    retargeting = RetargetingConfig.load_from_file(config_path).build()

    hand_type = "Right" if "right" in config_path.lower() else "Left"
    detector = SingleHandDetector(hand_type=hand_type, selfie=False)

    sapien.render.set_viewer_shader_dir("default")
    sapien.render.set_camera_shader_dir("default")

    config = RetargetingConfig.load_from_file(config_path)

    # Setup
    scene = sapien.Scene()
    render_mat = sapien.render.RenderMaterial()
    render_mat.base_color = [0.06, 0.08, 0.12, 1]
    render_mat.metallic = 0.0
    render_mat.roughness = 0.9
    render_mat.specular = 0.8
    scene.add_ground(-0.2, render_material=render_mat, render_half_size=[1000, 1000])

    # Lighting
    scene.add_directional_light(np.array([1, 1, -1]), np.array([3, 3, 3]))
    scene.add_point_light(np.array([2, 2, 2]), np.array([2, 2, 2]), shadow=False)
    scene.add_point_light(np.array([2, -2, 2]), np.array([2, 2, 2]), shadow=False)
    scene.set_environment_map(create_dome_envmap(sky_color=[0.2, 0.2, 0.2], ground_color=[0.2, 0.2, 0.2]))
    scene.add_area_light_for_ray_tracing(sapien.Pose([2, 1, 2], [0.707, 0, 0.707, 0]), np.array([1, 1, 1]), 5, 5)

    # Camera
    cam = scene.add_camera(name="Cheese!", width=600, height=600, fovy=1, near=0.1, far=10)
    cam.set_local_pose(sapien.Pose([0.50, 0, 0.0], [0, 0, 0, -1]))

    viewer = Viewer()
    viewer.set_scene(scene)
    viewer.control_window.show_origin_frame = False
    viewer.control_window.move_speed = 0.01
    viewer.control_window.toggle_camera_lines(False)
    viewer.set_camera_pose(cam.get_local_pose())

    # Load robot and set it to a good pose to take picture
    loader = scene.create_urdf_loader()
    filepath = Path(config.urdf_path)
    robot_name = filepath.stem
    loader.load_multiple_collisions_from_file = True
    if "ability" in robot_name:
        loader.scale = 1.5
    elif "dclaw" in robot_name:
        loader.scale = 1.25
    elif "allegro" in robot_name:
        loader.scale = 1.4
    elif "shadow" in robot_name:
        loader.scale = 0.9
    elif "bhand" in robot_name:
        loader.scale = 1.5
    elif "leap" in robot_name:
        loader.scale = 1.4
    elif "svh" in robot_name:
        loader.scale = 1.5

    if "glb" not in robot_name:
        filepath = str(filepath).replace(".urdf", "_glb.urdf")
    else:
        filepath = str(filepath)

    robot = loader.load(filepath)

    if "ability" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.15]))
    elif "shadow" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.2]))
    elif "dclaw" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.15]))
    elif "allegro" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.05]))
    elif "bhand" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.2]))
    elif "leap" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.15]))
    elif "svh" in robot_name:
        robot.set_pose(sapien.Pose([0, 0, -0.13]))

    # Different robot loader may have different orders for joints
    sapien_joint_names = [joint.get_name() for joint in robot.get_active_joints()]
    retargeting_joint_names = retargeting.joint_names
    retargeting_to_sapien = np.array([retargeting_joint_names.index(name) for name in sapien_joint_names]).astype(int)

    while True:
        try:
            rgb = queue.get(timeout=100)

        except Empty:
            logger.error(f"Fail to fetch image from camera in 5 secs. Please check your web camera device.")
            return
        print("get rgb!!!!!!!!!!!!!!!!!!1111")
        _, joint_pos, _, _ ,_,wrist_3d= detector.detect(rgb)
        if joint_pos is None:
            logger.warning(f"{hand_type} hand is not detected.")
        
        else:
            # 企图加入mano
            checkpoint_path = r'/home/keyan/workplace/frankmocap/extra_data/hand_module/pretrained_weights/pose_shape_best.pth' 
            smpl_dir = r"/home/keyan/workplace/frankmocap/extra_data/hand_module/"  
            # img_original_bgr = cv2.imread(r"/home/keyan/workplace/frankmocap/scripts/hand.jpg") 


            hand_mocap = HandMocap(regressor_checkpoint=checkpoint_path, smpl_dir=smpl_dir, device=torch.device('cuda'))


            img_h, img_w = rgb.shape[:2]
            hand_bbox_list = [dict(right_hand=np.array([0, 0, img_w, img_h]))]  


            pred_output_list = hand_mocap.regress(rgb, hand_bbox_list, add_margin=False)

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
            

            qpos=np.array(leap_hand_output)

            # retargeting_type = retargeting.optimizer.retargeting_type
            # indices = retargeting.optimizer.target_link_human_indices
            # if retargeting_type == "POSITION":
            #     indices = indices
            #     ref_value = joint_pos[indices, :]
            # else:
            #     origin_indices = indices[0, :]
            #     task_indices = indices[1, :]
            #     ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]
            # print("indices shape: ", indices.shape)
            # print("indices: ", indices)
            # print("ref_value shape: ", ref_value.shape)
            # print("ref_value: ", ref_value)
            # qpos = retargeting.retarget(ref_value)
            robot.set_qpos(qpos[retargeting_to_sapien])
            print("qpos:",qpos)
            #I add the postion of the wrist 2024/7/25


            # wrist_pose = sapien.Pose(wrist_3d, [1,0,0,0])#7/26 change the rotation matrix from[0,0,0,1] to [1,0,0,0]
            # wrist_link = robot.get_links()[0]
            # wrist_link.set_pose(wrist_pose)
        print("start render!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        for _ in range(10):
            viewer.render()


# def produce_frame(queue: multiprocessing.Queue, camera_path: Optional[str] = None):
#     width = 640
#     height = 480
#     fps = 30
#     pipeline = rs.pipeline()
#     config = rs.config()
#     config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
#     config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

#     profile = pipeline.start(config)
#     device = profile.get_device()
#     device.hardware_reset()
#     if pipeline != None:
#         while 1:
#             frames = pipeline.wait_for_frames()
#             color_frame = frames.get_color_frame()
#             color_image = np.asanyarray(color_frame.get_data())
#             image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
#             queue.put(image)
#             time.sleep(1 / 30.0)
#             cv2.imshow("demo", color_image)

#             if cv2.waitKey(1) & 0xFF == ord("q"):
#                 break


    # # if camera_path is None:
    # #     cap = cv2.VideoCapture(4)
    # # else:
    # #     cap = cv2.VideoCapture(camera_path)
    #
    # while cap.isOpened():
    #     success, image = cap.read()
    #     if not success:
    #         continue
    #     frame = image
    #     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    #     queue.put(image)
    #     time.sleep(1 / 30.0)
    #     cv2.imshow("demo", frame)
    #
    #     if cv2.waitKey(1) & 0xFF == ord("q"):
    #         break

def produce_frame(queue: multiprocessing.Queue, camera_path: Optional[str] = None):
    if camera_path is None:
        cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(camera_path)

    while cap.isOpened():
        success, image = cap.read()
        time.sleep(1)
        if not success:
            continue
        print("image get!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        queue.put(image)
        queue.get() if queue.qsize() > 1 else time.sleep(0.05)
        cv2.imshow("demo", image)

def main(
    robot_name: RobotName, retargeting_type: RetargetingType, hand_type: HandType, camera_path: Optional[str] = None
):
    """
    Detects the human hand pose from a video and translates the human pose trajectory into a robot pose trajectory.

    Args:
        robot_name: The identifier for the robot. This should match one of the default supported robots.
        retargeting_type: The type of retargeting, each type corresponds to a different retargeting algorithm.
        hand_type: Specifies which hand is being tracked, either left or right.
            Please note that retargeting is specific to the same type of hand: a left robot hand can only be retargeted
            to another left robot hand, and the same applies for the right hand.
        camera_path: the device path to feed to opencv to open the web camera. It will use 0 by default.
    """

    if(torch.cuda.is_available()) :
        print("cuda is available !!!!!!!!!!!!!")
    else :
        print("cuda not available !!!!!!")
    
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).absolute().parent.parent.parent / "assets" / "robots" / "hands"

    queue = multiprocessing.Queue(maxsize=1000)
    producer_process = multiprocessing.Process(target=produce_frame, args=(queue, camera_path))
    consumer_process = multiprocessing.Process(target=start_retargeting, args=(queue, str(robot_dir), str(config_path)))

    producer_process.start()
    consumer_process.start()

    producer_process.join()
    consumer_process.join()
    time.sleep(5)

    print("done!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")


if __name__ == "__main__":
    tyro.cli(main)
