import multiprocessing
import time
from pathlib import Path
from queue import Empty
from typing import Optional


import datetime
import pyrealsense2 as rs

import cv2
import numpy as np
import sapien
import tyro
import json
import requests
from loguru import logger
from sapien.asset import create_dome_envmap
from sapien.utils import Viewer

from dex_retargeting.constants import RobotName, RetargetingType, HandType, get_default_config_path
from dex_retargeting.retargeting_config import RetargetingConfig
from single_hand_detector import SingleHandDetector
from leap_hand_utils.leap_hand_model import LeapNode
from scipy.spatial.transform import Rotation as R

def start_retargeting(queue: multiprocessing.Queue, queue2: multiprocessing.Queue, robot_dir: str, config_path: str):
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
    leap_hand = LeapNode()
    # while True:
    #     leap_hand.set_allegro(np.zeros(16))
    #     print("Position: " + str(leap_hand.read_pos()))
    #     time.sleep(0.03)
    # iii = 0
    start = 0

    # res = requests.get('http://172.19.48.112:8001/pose')

    while True:
        try:
            rgb, depth = queue.get(timeout=10)
        except Empty:
            logger.error(f"Fail to fetch image from camera in 5 secs. Please check your web camera device.")
            return
        num_box, joint_pos, keypoint_2d, mediapipe_wrist_rot, wrist_2d, wrist_3d = detector.detect(rgb)
        try:
            # print(mediapipe_wrist_rot)
            pass
        except:
            pass
        if joint_pos is None:
            # logger.warning(f"{hand_type} hand is not detected.")
            pass
        else:
            retargeting_type = retargeting.optimizer.retargeting_type
            indices = retargeting.optimizer.target_link_human_indices
            if retargeting_type == "POSITION":
                indices = indices
                ref_value = joint_pos[indices, :]
            else:
                origin_indices = indices[0, :]
                task_indices = indices[1, :]
                ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]
            qpos = retargeting.retarget(ref_value)

            r = R.from_matrix(mediapipe_wrist_rot)
            r = r.as_matrix() @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
                 # @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
            r = R.from_matrix(r)
            r = r.as_quat()

            robot.set_qpos(qpos[retargeting_to_sapien])

            # print(wrist_2d)
            # print(wrist_3d)
            # print(int(wrist_2d[0]*640),int(wrist_2d[1]*480))
            c_z = depth[min(int(wrist_2d[1]*480), 479), max(0, min(int(wrist_2d[0]*640)+10, 639))]
            if c_z == np.nan:
                c_z = depth[min(int(wrist_2d[1]*480), 479), max(0, min(int(wrist_2d[0]*640)+30, 639))]
            c_x = max(min(1-wrist_2d[0], 1), 0)
            c_y = max(min(wrist_2d[1], 1), 0)
            if 0.4<c_x<0.6 and 0.4<c_y<0.6 and  c_z != np.nan and 1.1<c_z<1.2:
                start += 1
                if start < 50:
                    print(start)
            elif start < 50:
                print(c_x, c_y, c_z)
            if start > 50 and c_z != np.nan:
                pose = {'tx': 0.40216623183012307,
                               'ty': -0.011897912054225851,
                               'tz': 0.5445625810157142,
                               'qx': -0.9973255937105004,
                               'qy': -0.046516545826671016,
                               'qz': -0.0260495821091272,
                               'qw': -0.049992903159278256}
                pose['tz'] = pose['tz'] - max(min((1.2 - c_z), 0.35), -0.35)
                pose['tx'] = pose['tx'] + max(min((0.5 - c_y), 0.2), -0.1)
                pose['ty'] = pose['ty'] + max(min((0.5 - c_x), 0.15), -0.15)
                queue2.put(pose)
                queue2.get() if queue2.qsize() > 1 else time.sleep(0.01)

            # wrist_pose = sapien.Pose(wrist_3d, [r[0], r[1], r[2], r[3]])
            # robot.set_root_pose(wrist_pose)
            # wrist_link = robot.get_links()[0]
            # wrist_link.set_pose(wrist_pose)

            index = np.array([1, 0, 2, 3, 9, 8, 10, 11, 13, 12, 14, 15, 4, 5, 6, 7])
            leap_hand.set_allegro(qpos[index])
        for _ in range(2):
            viewer.render()
        # time.sleep(0.05)


    # while True:
    #     try:
    #         rgb = queue.get(timeout=5)
    #     except Empty:
    #         logger.error(f"Fail to fetch image from camera in 5 secs. Please check your web camera device.")
    #         return
    #
    #     _, joint_pos, _, _ = detector.detect(rgb)
    #     if joint_pos is None:
    #         logger.warning(f"{hand_type} hand is not detected.")
    #     else:
    #         retargeting_type = retargeting.optimizer.retargeting_type
    #         indices = retargeting.optimizer.target_link_human_indices
    #         if retargeting_type == "POSITION":
    #             indices = indices
    #             ref_value = joint_pos[indices, :]
    #         else:
    #             origin_indices = indices[0, :]
    #             task_indices = indices[1, :]
    #             ref_value = joint_pos[task_indices, :] - joint_pos[origin_indices, :]
    #         # print("indices shape: ", indices.shape)
    #         # print("indices: ", indices)
    #         # print("ref_value shape: ", ref_value.shape)
    #         # print("ref_value: ", ref_value)
    #         qpos = retargeting.retarget(ref_value)
    #         robot.set_qpos(qpos[retargeting_to_sapien])
    #
    #     for _ in range(2):
    #         viewer.render()


def produce_frame(queue: multiprocessing.Queue, camera_path: Optional[str] = None):
    width = 640
    height = 480
    fps = 30
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    profile = pipeline.start(config)
    device = profile.get_device()
    device.hardware_reset()
    if pipeline != None:
        while 1:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            # 获取深度信息，以米为单位
            depth_image = np.asanyarray(depth_frame.get_data())
            depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            depth_image_in_meters = depth_image * depth_scale
            # 将无效的深度值设置为NaN
            depth_image_in_meters[depth_image == 0] = np.nan
            color_image = np.asanyarray(color_frame.get_data())

            image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            depth_image = depth_image_in_meters
            queue.put((image,depth_image))
            queue.get() if queue.qsize() > 1 else time.sleep(0.05)
            # time.sleep(1 / 30.0)
            cv2.imshow("demo", color_image)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

def franka_pose(q):
    while True:
        pose = q.get()
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        res = requests.post('http://172.19.48.112:8001/pose',pose)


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
    config_path = get_default_config_path(robot_name, retargeting_type, hand_type)
    robot_dir = Path(__file__).absolute().parent.parent.parent / "assets" / "robots" / "hands"

    queue = multiprocessing.Queue(maxsize=1000)
    queue2 = multiprocessing.Queue(maxsize=10)
    producer_process = multiprocessing.Process(target=produce_frame, args=(queue, camera_path))
    consumer_process = multiprocessing.Process(target=start_retargeting, args=(queue, queue2, str(robot_dir), str(config_path)))
    franka_process = multiprocessing.Process(target=franka_pose, args=(queue2, ))

    producer_process.start()
    consumer_process.start()
    franka_process.start()

    producer_process.join()
    consumer_process.join()
    franka_process.join()
    time.sleep(5)

    print("done")


if __name__ == "__main__":
    tyro.cli(main)
