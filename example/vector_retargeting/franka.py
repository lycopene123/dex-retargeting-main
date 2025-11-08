import json
import requests

res = requests.get('http://172.19.48.112:8001/pose')
angle = requests.get('http://172.19.48.112:8001/joint_angles')
pose = json.loads(res.content)
print(pose)

angle = json.loads(angle.content)
print(angle)
# angle["panda_joint6"] -= 0.0005
angle = {'panda_joint1': -0.524097792678738, 'panda_joint2': -0.23167620393331928, 'panda_joint3': 0.4649970473908541, 'panda_joint4': -1.6823267793245034, 'panda_joint5': -0.22862052299554453, 'panda_joint6': 1.8917358822822568, 'panda_joint7': 0.5159760451221603}

print(angle)
res = requests.post('http://172.19.48.112:8001/joint_angles',angle)