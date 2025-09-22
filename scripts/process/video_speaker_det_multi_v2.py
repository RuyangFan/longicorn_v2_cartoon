"""
# TODO 视频的说话人检测
输入：每个追踪结果裁剪后的视频
输出：每个输入裁剪后视频的主动说话人评估分数


# 使用dataloader中的collate_fn实现多进程
"""

"""
# TODO 视频的说话人检测
输入：每个追踪结果裁剪后的视频
输出：每个输入裁剪后视频的主动说话人评估分数
"""


import os
import sys
import cv2
import math
import glob
import time
import tqdm
import numpy
import pickle
import argparse
import easydict
import python_speech_features
from scipy.io import wavfile
import torch
from torch.utils.data import Dataset, DataLoader

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(CURR_DIR))
sys.path.insert(0, ROOT_DIR)

from longicorn.models.data.talkNet import talkNet
PATH_TalkSet = os.path.join(ROOT_DIR, 'weights/pretrain_TalkSet.model')


class SpeakerDetector(Dataset):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        self.video_path_list = []
        self.initList()

    def initList(self):
        videos = glob.glob(os.path.join(self.cfg.load_video_path, "*.mp4"))
        videos.sort()
        self.video_path_list = videos
        os.makedirs(self.cfg.save_scores_pckl_path, exist_ok=True)

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, idx):
        return self.video_path_list[idx]


class SpeakerDetCollateFn(object):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        self.device = torch.device('cpu')
        self.speaker_detector = talkNet()
        self.pretrainModel = PATH_TalkSet
        self.speaker_detector.loadParameters(self.pretrainModel)
        sys.stderr.write("Model %s loaded from previous state! \r\n" % self.pretrainModel)
        self.speaker_detector.to(self.device)
        self.speaker_detector.eval()

    def __call__(self, batch, *args, **kwargs):
        if len(batch) == 1:
            self.generate_and_save_scores_pick(batch[0])
        else:
            for v in batch:
                self.generate_and_save_scores_pick(v)


    def speaker_detect(self, crop_video_path):    # 视频场景检测

        files = glob.glob("%s/*.mp4" % crop_video_path)
        files.sort()
        scores = self.evaluate_network(files, crop_video_path)  # 说话人检测

        return scores   # 每个场景的分数


    def generate_and_save_scores_pick(self, input_path):
        video_path = input_path    # 视频输入地址
        crop_video_path = os.path.join(self.cfg.load_crop_video_path, os.path.splitext(os.path.basename(video_path))[0])
        save_score_pckl_path = os.path.join(self.cfg.save_scores_pckl_path, os.path.splitext(os.path.basename(video_path))[0]+'_scores.pckl')
        if os.path.exists(save_score_pckl_path):
            print('->' * 20 ,f"{video_path} - complete speaker detection")
        else:
            print('->' * 20, video_path)

            allscores = self.speaker_detect(crop_video_path)

            with open(save_score_pckl_path, 'wb') as fil:
                pickle.dump(allscores, fil)
            sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Scores extracted and saved in %s \r\n" % save_score_pckl_path)


    def evaluate_network(self, files, crop_video_path):
        # GPU: active speaker detection by pretrained TalkNet
        s = self.speaker_detector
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



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video',  # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--load_crop_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/cropvideo_speaker',  # Source Video Roots
                            help='path of the directory for loading crop videos')
    parser.add_argument('--save_scores_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/scores_pckl2',    # Saving Roots
                            help='path of the directory for saving frames of videos')
    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')
    parser.add_argument('--batch_size', type=int, default=20,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=50,
                            help='audio sampling rate')

    args = parser.parse_args()

    cfg = easydict.EasyDict(vars(args))

    dataset = SpeakerDetector(cfg)
    collate_fn = SpeakerDetCollateFn(cfg)
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, collate_fn=collate_fn)

    n = len(dataset)
    print('len(dataset) :: ', n)

    for i, video_path in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip
        print('-='*20, i+1, ' / ', n)

    print('done')





