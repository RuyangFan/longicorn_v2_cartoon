"""
# TODO 根据scores.pckl从裁剪的视频中选择说话者的视频
"""
import os
import glob
import time
import argparse
import pickle
import torch
import shutil
import numpy as np
from torch.utils.data import Dataset, DataLoader




class TalkHeadCopy(Dataset):
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda')
        self.total_idx = 0
        self.start_time = time.time()

        self.path_to_mp4 = args.load_video_path
        self.path_to_scores_pckl = args.load_scores_pckl_path
        self.save_talkhead_video_path = args.save_talkhead_video_path
        self.load_crop_video_path = args.load_crop_video_path

        os.makedirs(self.save_talkhead_video_path, exist_ok=True)

        self.video_path_list = []

        self.total_num_list = []
        self.initList()

    def initList(self):
        length = 0
        videos = glob.glob(os.path.join(self.path_to_mp4, "*.mp4"))
        videos.sort()
        print('videos', videos)

        self.video_path_list = videos
        self.length = len(self.video_path_list)

    # 计算平滑后的结果
    def smooth_score(self,arr):
        smoothed = np.copy(arr)
        for fidx in range(len(arr)):
            start_idx = max(fidx - 2, 0)
            end_idx = min(fidx + 3, len(arr))
            smoothed[fidx] = np.mean(arr[start_idx:end_idx])
        return smoothed

    def com_p_n(self, scores):

        scores_list = self.smooth_score(np.array(scores)).tolist()

        positive_count = sum(1 for number in scores_list if number > 0)
        # print("1：", positive_count)
        negative_count = sum(1 for number in scores_list if number < 0)
        # print("-1：", negative_count)
        if positive_count > negative_count and len(scores_list) > 25:
            return 1
        else:
            return -1

    def select_speaker_video(self, scores):
        # mean_scores_list = [np.sum(score.tolist()) for score in scores]
        mean_scores_list = [self.com_p_n(score.tolist()) for score in scores]
        return mean_scores_list



    def generate_and_save_frame(self, idx):
        video_path = self.video_path_list[idx]
        scores_pckl_path = os.path.join(self.path_to_scores_pckl, os.path.splitext(os.path.basename(video_path))[0]+'_scores.pckl')
        crop_video_path = os.path.join(self.load_crop_video_path, os.path.splitext(os.path.basename(video_path))[0])
        print('->' * 20, video_path)
        os.makedirs(os.path.dirname(os.path.dirname(self.save_talkhead_video_path)), exist_ok=True)
        os.makedirs(os.path.dirname(self.save_talkhead_video_path), exist_ok=True)

        fil = open(scores_pckl_path, 'rb')
        scores = pickle.load(fil)

        mean_scores_list = self.select_speaker_video(scores)
        # copy视频到新的文件夹
        # 找到大于等于0的值的索引
        # 找到大于等于0的值的索引
        indices = [i for i, value in enumerate(mean_scores_list) if value >= 0]
        self.copy_video(crop_video_path, indices)



    def copy_video(self, crop_video_path, indices):
        files = glob.glob("%s/*.mp4" % crop_video_path)
        files.sort()
        print(len(files))
        print(len(indices))
        print(indices)
        source_path_list = [files[i] for i in indices if i < len(files)]
        for source_path in source_path_list:
            destination_path = os.path.join(self.save_talkhead_video_path, os.path.basename(crop_video_path)+'_'+os.path.basename(source_path))
            try:
                shutil.copyfile(source_path, destination_path)
                print(f" video successfully copied from {source_path} to {destination_path}")
            except FileNotFoundError:
                print(f"File not found {source_path}, please check the path is correct.")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        start_time = time.time()
        # <1>
        # self.generate_and_save_frame(idx)

        return [0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Desktop/test_bilibili_20/25fps_video',  # Source Video Roots
                            help='path of the directory for loading videos')

    parser.add_argument('--save_talkhead_video_path', type=str, default='/Users/ryf/Desktop/test_bilibili_20/talk_head_video3',  # Source Video Roots
                            help='path of the directory for loading videos')

    parser.add_argument('--load_crop_video_path', type=str, default='/Users/ryf/Desktop/test_bilibili_20/cropvideo',  # Source Video Roots
                            help='path of the directory for loading crop videos')

    parser.add_argument('--load_scores_pckl_path', type=str, default='/Users/ryf/Desktop/test_bilibili_20/scores_pckl',    # Saving Roots
                            help='path of the directory for scores')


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

    dataset = TalkHeadCopy(args)
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)

    n = len(dataset)
    print('len(dataset) :: ', n)

    start_time = time.time()
    for i, video_path in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip

        print('-=' * 20, i+1, ' / ', n)
        # print(video_path)
        # <2>
        dataset.generate_and_save_frame(i)

        time.sleep(1.0)

    print('done')
