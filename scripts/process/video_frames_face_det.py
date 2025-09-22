"""
# TODO 视频帧的人脸检测
输入：视频的所有帧图像
输出：所有帧的人脸检测信息，结果保存为 video_name_faces.pckl文件

例如：
    每一个人脸框的坐标信息如下格式：
        # 	{'frame': 0,
        #   'bbox': [212.32974243164062,
        #    265.1640930175781,
        #    347.54266357421875,
        #    444.753173828125],
        #   'conf': 0.9998290538787842}}

每一帧，有多少人脸就有多少个字典。有多少帧图像，就有多少个人脸检测信息列表,一个视频生成一个video_name_faces.pckl文件
"""

import os
import sys
import glob
import time
import pickle
import argparse
import cv2
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader


CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(CURR_DIR))
sys.path.insert(0, ROOT_DIR)

# 倒入人脸检测模型
from longicorn.models.data.faceDetector.s3fd import S3FD
from longicorn.models.data.faceDetector.DASS_Det.cartoonface_det import DASSDET



class FaceDetector(Dataset):
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda')
        # self.device = torch.device('cpu')
        # self.device = torch.device('mps')
        self.facedetScale = 0.25
        self.face_style = args.face_style

        if self.face_style == 'right':
            self.facedetector = S3FD(device=self.device)    # 实例化正常人脸检测器
        else:
            self.facedetector = DASSDET(device=self.device)     # 实例化卡通人脸检测器

        self.total_idx = 0
        self.start_time = time.time()

        self.path_to_video = args.load_video_path
        self.path_to_frames = args.load_frames_path
        self.path_to_pckl = args.save_face_pckl_path

        os.makedirs(self.path_to_pckl, exist_ok=True)

        self.video_path_list = []

        self.total_num_list = []
        self.initList()

    def initList(self):

        videos = glob.glob(os.path.join(self.path_to_video, "*.mp4"))
        videos.sort()
        print('videos', videos)
        self.video_path_list = videos
        self.length = len(self.video_path_list)


    def face_detect(self, input_path, output_path):    # 视频场景检测
        # GPU: Face detection, output is the list contains the face location and score in this frame
        flist = glob.glob(os.path.join(input_path, '*.jpg'))  # 获得所有视频帧的路径
        flist.sort()  # 按照帧名进行排序
        dets = []  # 创建一个空列表，用于存储每帧的人脸检测结果。
        for fidx, fname in enumerate(flist):  # 开始处理每一帧
            image = cv2.imread(fname)  # 读取帧图像
            if self.face_style == 'right':
                imageNumpy = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像的颜色空间从 BGR 转换为 RGB
                bboxes = self.facedetector.detect_faces(imageNumpy, conf_th=0.9, scales=[self.facedetScale])  # 进行人脸检测，scales控制图像进网络前的放缩尺度
            else:
                bboxes = self.facedetector.detect_faces(image)
                # imageNumpy = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像的颜色空间从 BGR 转换为 RGB
                # bboxes = self.facedetector.detect_faces(imageNumpy, conf_th=0.9, scales=[self.facedetScale])

            dets.append([])  # 每处理一张帧，就在dets中嵌套添加一个空列表[]

            for bbox in bboxes:
                dets[-1].append({'frame': fidx, 'bbox': (bbox[:-1]).tolist(),
                                 'conf': bbox[-1]})  # dets has the frames info, bbox info, conf info
            sys.stderr.write('%s-%05d; %d dets\r' % (input_path, fidx, len(dets[-1])))# 打印每帧检测到人脸的数量
            sys.stderr.flush()  # 刷新输出
        savePath = output_path  # 创建帧存储文件
        with open(savePath, 'wb') as fil:  # 存贮所有帧的检测信息
            pickle.dump(dets, fil)
        return dets  # 返回所有帧的检测信息


    def generate_and_save_face_pick(self, idx):
        input_video_path = self.video_path_list[idx]    # 视频输入地址
        input_path = os.path.join(self.path_to_frames, os.path.splitext(os.path.basename(input_video_path))[0])
        output_path = os.path.join(self.path_to_pckl, os.path.splitext(os.path.basename(input_path))[0] + '_face.pckl')
        print('->' * 20, input_path)
        # 检查输出文件夹地址是否存在
        os.makedirs(os.path.dirname(os.path.dirname(output_path)), exist_ok=True)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        self.face_detect(input_path, output_path)

        return 0

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        start_time = time.time()
        # <1>
        # self.scene_detect(idx)

        return [0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_frames_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_frames1',  # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video1',  # Source Video Roots cartoon
                            help='path of the directory for loading videos')
    parser.add_argument('--save_face_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/face_pckl_1',    # Saving Roots
                            help='path of the directory for saving frames of videos')

    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')
    parser.add_argument('--face_style', type=str, default='cartoon',
                        help='Face style ： right, cartoon')
    parser.add_argument('--batch_size', type=int, default=1,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=0,
                            help='audio sampling rate')


    args = parser.parse_args()
    count = 0

    dataset = FaceDetector(args)
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    n = len(dataset)
    print('len(dataset) :: ', n)

    start_time = time.time()
    for i, video_path in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip

        print('-='*20, i+1, ' / ', n)
        #print(video_path)
        # <2>
        dataset.generate_and_save_face_pick(i)

        time.sleep(1.0)

    print('done')




