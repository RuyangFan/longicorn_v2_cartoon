""""""
#
# TODO: 1. multi processes
#       2. wait for subprocess finish
#       3. sleep some time to lower the io call for storage
#
#
# ----------------------------------------------------------------------------

import os
import sys
import cv2
import glob
import time
import argparse
import subprocess
import random
import shutil
from tqdm import tqdm
from datetime import datetime

import matplotlib
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader


def change_video_fps(input_path, output_path, fps):
    command = f'ffmpeg -i {input_path} -r {fps} {output_path}'
    subprocess.call(command, shell=True)
    

class Dataset_(Dataset):
    def __init__(self,args):
        self.args=args
        self.device = torch.device('cuda')
        self.total_idx = 0
        self.start_time = time.time()

        self.path_to_mp4   = args.load_video_path
        self.path_to_frame = args.save_video_path
        
        os.makedirs(self.path_to_frame, exist_ok=True)
        
        self.video_path_list= []
        self.frame_dir_path_list= []

        self.total_num_list = []
        self.initList()

    def initList(self):
        length = 0
        videos = glob.glob(os.path.join(self.path_to_mp4, "*.mp4")) 
        videos.sort()
        print('videos', videos)
            
        for video in videos:
            #self.frame_dir_path_list.append(video.replace('videos/','videos_25/'))
            di, fl = os.path.split(video)
            out_fl = os.path.join(self.path_to_frame, fl)
            self.frame_dir_path_list.append(out_fl)

        self.video_path_list = videos
        self.frame_dir_path_list = self.frame_dir_path_list
        self.length = len(self.video_path_list)

    def change_video_fps(self, fps, input_path, output_path):
        template = 'ffmpeg -y -i {} -c:v libx264 -r {} {}'
        command = template.format(input_path, fps, output_path)
        subprocess.call(command, shell=True)

    def generate_and_save_frame(self, idx):
        input_path = self.video_path_list[idx]
        output_path = self.frame_dir_path_list[idx]
        print('->' * 20, input_path)
        os.makedirs(os.path.dirname(os.path.dirname(output_path)), exist_ok=True)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        self.change_video_fps(args.fps, input_path, output_path)

        return 0 

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        start_time = time.time()
        # <1>
        #self.generate_and_save_frame(idx)
    
        return [0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/ori_video',  # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--save_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video',    # Saving Roots
                            help='path of the directory for saving frames of videos')

    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')

    parser.add_argument('--fps', type=int, default=25,
                            help='fps')
    parser.add_argument('--batch_size', type=int, default=1,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=6,
                            help='audio sampling rate')
    args = parser.parse_args()
    count = 0

    dataset = Dataset_(args)
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    n = len(dataset)
    print('len(dataset) :: ', n)

    start_time = time.time()
    for i, video_path in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip

        print('-='*20, i, ' / ', n)
        #print(video_path)
        # <2>
        dataset.generate_and_save_frame(i)

        time.sleep(1.0)

    print('done')


