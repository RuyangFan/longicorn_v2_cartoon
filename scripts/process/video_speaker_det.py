"""
# TODO 视频的说话人检测
输入：每个追踪结果裁剪后的视频
输出：每个输入裁剪后视频的主动说话人评估分数
"""


import os
import sys
import glob
import cv2
import time
import argparse
import pickle
import numpy
import tqdm
import math
from pathlib import Path
import python_speech_features
from scipy.io import wavfile
import torch
from torch.utils.data import Dataset, DataLoader

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(CURR_DIR))
sys.path.insert(0, ROOT_DIR)

from longicorn.models.data.talkNet import talkNet

# PATH_TalkSet = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')), 'chameleon/models/data/pretrain_TalkSet.model')
PATH_TalkSet = os.path.join(ROOT_DIR, 'weights/pretrain_TalkSet.model')
class SpeakerDetector(Dataset):

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cpu')
        self.speaker_detector = talkNet()
        self.pretrainModel = PATH_TalkSet
        self.speaker_detector.loadParameters(self.pretrainModel)
        sys.stderr.write("Model %s loaded from previous state! \r\n" % self.pretrainModel)
        self.speaker_detector.eval()

        self.total_idx = 0
        self.start_time = time.time()

        self.path_to_mp4 = args.load_video_path
        self.path_to_scores_pckl = args.save_scores_pckl_path
        # self.path_to_track_pckl = args.load_track_pckl_path
        self.path_to_crop_video = args.load_crop_video_path
        os.makedirs(self.path_to_scores_pckl, exist_ok=True)

        self.video_path_list = []
        self.pckl_dir_path_list = []

        self.total_num_list = []
        self.initList()

    def initList(self):
        length = 0
        videos = glob.glob(os.path.join(self.path_to_mp4, "*.mp4"))
        videos.sort()
        print('videos', videos)

        # for video in videos:
        #     # self.frame_dir_path_list.append(video.replace('videos/','videos_25/'))
        #     di, fl = os.path.split(video)
        #     base_name, _ = os.path.splitext(fl)
        #     out_fl = os.path.join(self.path_to_track_pckl, f"{base_name}_scene.pckl")
        #     self.pckl_dir_path_list.append(out_fl)

        self.video_path_list = videos
        # self.pckl_dir_path_list = self.pckl_dir_path_list
        self.length = len(self.video_path_list)


    def speaker_detect(self, crop_video_path):    # 视频场景检测

        files = glob.glob("%s/*.mp4" % crop_video_path)
        files.sort()
        scores = self.evaluate_network(files, crop_video_path)  # 说话人检测

        return scores   # 每个场景的分数


    def generate_and_save_scores_pick(self, idx):
        video_path = self.video_path_list[idx]    # 视频输入地址
        crop_video_path = os.path.join(self.path_to_crop_video, os.path.splitext(os.path.basename(video_path))[0])
        # track_pckl_path = os.path.join(self.path_to_track_pckl,os.path.splitext(os.path.basename(video_path))[0]+'_track.pckl')
        save_score_pckl_path = os.path.join(self.path_to_scores_pckl, os.path.splitext(os.path.basename(video_path))[0]+'_scores.pckl')

        print('->' * 20, video_path)
        # 检查输出文件夹地址是否存在
        os.makedirs(os.path.dirname(os.path.dirname(self.path_to_scores_pckl)), exist_ok=True)
        os.makedirs(os.path.dirname(self.path_to_scores_pckl), exist_ok=True)

        allscores = self.speaker_detect(crop_video_path)

        with open(save_score_pckl_path, 'wb') as fil:
            pickle.dump(allscores, fil)
        sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Scores extracted and saved in %s \r\n" % save_score_pckl_path)


    def evaluate_network(self, files, crop_video_path):
        # GPU: active speaker detection by pretrained TalkNet
        s = self.speaker_detector.to(self.device)
        allScores = []
        # durationSet = {1,2,4,6} # To make the result more reliable
        durationSet = {1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6}  # Use this line can get more reliable result
        for file in tqdm.tqdm(files, total=len(files)):
            fileName = os.path.splitext(file.split('/')[-1])[0]  # Load audio and video
            _, audio = wavfile.read(os.path.join(crop_video_path, fileName + '.wav'))  # 音频对象
            audioFeature = python_speech_features.mfcc(audio, 16000, numcep=13, winlen=0.025, winstep=0.010)
            # video = cv2.VideoCapture(os.path.join(args.pycropPath, fileName + '.avi'))
            video = cv2.VideoCapture(os.path.join(crop_video_path, fileName + '.mp4'))  # 视频对象
            videoFeature = []
            while video.isOpened():
                ret, frames = video.read()
                if ret == True:
                    face = cv2.cvtColor(frames, cv2.COLOR_BGR2GRAY)
                    face = cv2.resize(face, (224, 224))
                    face = face[int(112 - (112 / 2)):int(112 + (112 / 2)), int(112 - (112 / 2)):int(112 + (112 / 2))]
                    videoFeature.append(face)
                else:
                    break
            video.release()
            videoFeature = numpy.array(videoFeature)
            length = min((audioFeature.shape[0] - audioFeature.shape[0] % 4) / 100, videoFeature.shape[0] / 25)
            audioFeature = audioFeature[:int(round(length * 100)), :]
            videoFeature = videoFeature[:int(round(length * 25)), :, :]
            allScore = []  # Evaluation use TalkNet
            for duration in durationSet:
                batchSize = int(math.ceil(length / duration))
                scores = []
                with torch.no_grad():
                    for i in range(batchSize):
                        # inputA = torch.FloatTensor(audioFeature[i * duration * 100:(i+1) * duration * 100,:]).unsqueeze(0).cuda()
                        inputA = torch.FloatTensor(
                            audioFeature[i * duration * 100:(i + 1) * duration * 100, :]).unsqueeze(0).to(self.device)#.cpu()
                        # inputV = torch.FloatTensor(videoFeature[i * duration * 25: (i+1) * duration * 25,:,:]).unsqueeze(0).cuda()
                        inputV = torch.FloatTensor(
                            videoFeature[i * duration * 25: (i + 1) * duration * 25, :, :]).unsqueeze(0).to(self.device)# .cpu()
                        embedA = s.model.forward_audio_frontend(inputA)
                        embedV = s.model.forward_visual_frontend(inputV)
                        embedA, embedV = s.model.forward_cross_attention(embedA, embedV)
                        out = s.model.forward_audio_visual_backend(embedA, embedV)
                        score = s.lossAV.forward(out, labels=None)
                        scores.extend(score)
                allScore.append(scores)
            allScore = numpy.round((numpy.mean(numpy.array(allScore), axis=0)), 1).astype(float)
            allScores.append(allScore)
        return allScores

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        start_time = time.time()
        # <1>
        # self.scene_detect(idx)

        return [0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video1',  # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--load_crop_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/cropvideo_speaker_2',  # Source Video Roots
                            help='path of the directory for loading crop videos')

    # parser.add_argument('--load_track_pckl_path', type=str, default='/Users/ryf/Desktop/TEST/track_pckl',    # Saving Roots
    #                         help='path of the directory for scores')
    parser.add_argument('--save_scores_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/scores_pckl_2',    # Saving Roots
                            help='path of the directory for saving frames of videos')

    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')

    parser.add_argument('--batch_size', type=int, default=1,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=1,
                            help='audio sampling rate')

    args = parser.parse_args()
    count = 0

    dataset = SpeakerDetector(args)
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
        dataset.generate_and_save_scores_pick(i)

        time.sleep(1.0)

    print('done')





