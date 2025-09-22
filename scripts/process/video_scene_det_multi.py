"""
# TODO 视频场景检测
输入：视频
输出：
    输出是每个镜头的持续时间列表,包括【开始时间，开始帧号 结束时间，结束帧号】，结果保存为video_name_scene.pckl文件
    例如：
        假设一个视频中有两个场景，输出结果即为：
        [ (00:00:00.000 [frame=0, fps=25.000], 00:00:00.600 [frame=15, fps=25.000]),
        (00:00:00.600 [frame=15, fps=25.000], 00:00:02.400 [frame=60, fps=25.000])]
        第1个场景：00:00:00.000～00:00:00.600，frame=0～frame=15
        第2个场景：00:00:00.600～00:00:02.400，frame=15～frame=60


    一个视频生成一个video_name_scene.pckl
    使用pytorch的Dataset，Dataloader实现多进程
"""
import os
import sys
import glob
import time
import pickle
import argparse
import subprocess
import easydict
import torch
from torch.utils.data import Dataset, DataLoader

from scenedetect.video_manager import VideoManager
from scenedetect.scene_manager import SceneManager
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector


class SceneDetector(Dataset):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        self.video_path_list = []
        self.initList()

    def initList(self):
        videos = glob.glob(os.path.join(self.cfg.load_video_path, "*.mp4"))
        videos.sort()
        self.video_path_list = videos
        os.makedirs(self.cfg.save_scene_pckl_path, exist_ok=True)

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, idx):
        return self.video_path_list[idx]


class ScenceDetCollateFn(object):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg

    def __call__(self, batch, *args, **kwargs):
        if len(batch) == 1:
            self.generate_and_save_scene_pick(batch[0])
        else:
            for v in batch:
                self.generate_and_save_scene_pick(v)

    def scene_detect(self, input_path, output_path):    # 视频场景检测
        # CPU: Scene detection, output is the list of each shot's time duration	CPU:场景检测，输出是每个镜头的持续时间列表
        videoManager = VideoManager([input_path])  # 创建一个 VideoManager 对象，用于管理视频文件，传入视频文件路径
        statsManager = StatsManager()  # 创建一个 StatsManager 对象，用于管理场景检测的统计信息
        sceneManager = SceneManager(statsManager)  # 创建一个 SceneManager 对象，传入统计信息管理器
        sceneManager.add_detector(ContentDetector())  # 向 SceneManager 添加一个 ContentDetector 场景检测器
        baseTimecode = videoManager.get_base_timecode()  # 获取视频的基本时间码
        videoManager.set_downscale_factor()  # 设置视频缩放因子对每一帧尺度放缩，降低分辨率，以加快处理速度（使用默认值：1不放缩）
        videoManager.start()  # 启动视频管理器，准备读取视频帧
        sceneManager.detect_scenes(frame_source=videoManager)  # 使用 SceneManager 开始检测视频中的场景
        sceneList = sceneManager.get_scene_list(baseTimecode)  # 获取检测到的场景列表，场景列表中的每一项都是一个时间码范围
        savePath = output_path # 定义保存检测到的场景列表的路径

        # 如果未检测到任何场景，将整个视频作为一个场景处理
        if sceneList == []:
            sceneList = [(videoManager.get_base_timecode(), videoManager.get_current_timecode())]
        # 将场景列表保存到指定路径的文件中
        with open(savePath, 'wb') as fil:
            pickle.dump(sceneList, fil)
            sys.stderr.write('%s - scenes detected %d\n' % (output_path, len(sceneList)))

    def generate_and_save_scene_pick(self, input_path):
        output_path = self.get_save_dir(input_path)
        print('->' * 20, input_path)
        self.scene_detect(input_path, output_path)

    def get_save_dir(self, input_path):
        return os.path.join(self.cfg.save_scene_pckl_path, os.path.splitext(os.path.basename(input_path))[0] + '_scene.pckl')







if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video',  # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--save_scene_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/scene_pckl2',    # Saving Roots
                            help='path of the directory for saving frames of videos')

    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')

    parser.add_argument('--batch_size', type=int, default=1,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=30,
                            help='audio sampling rate')

    args = parser.parse_args()

    cfg = easydict.EasyDict(vars(args))

    dataset = SceneDetector(cfg)
    collate_fn = ScenceDetCollateFn(cfg)

    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, collate_fn=collate_fn)

    n = len(dataset)
    print('len(dataset) :: ', n)

    for i, video_path in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip

        print('-='*20, i+1, ' / ', n)

    print('done')


