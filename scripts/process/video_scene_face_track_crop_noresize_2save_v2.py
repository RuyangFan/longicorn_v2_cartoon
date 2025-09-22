"""
TODO 每个场景场景的人脸追踪

输入：当前视频片段每一帧的人脸box信息（scene场景信息，face人脸信息）
输出：所有符合追踪条件的人脸的追踪信息：

例如：
    [{'frame':[帧号],'bbox':[每一个帧号对应的bbox信息],{}]

"""
import os
import sys
import glob
import cv2
import time
import pickle
import argparse
import statistics
import numpy
import tqdm
import math
import subprocess
from scipy import signal
from scipy.io import wavfile
from scipy.interpolate import interp1d
import torch
from torch.utils.data import Dataset, DataLoader


class FaceTrack(Dataset):

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cpu')
        self.total_idx = 0
        self.start_time = time.time()
        self.numFailedDet = 10
        self.minTrack = 10
        self.minFaceSize = 1
        self.cropScale = 0.4
        self.nDataLoaderThread = 10

        self.path_to_mp4 = args.load_video_path
        self.path_to_audio = args.load_audio_path
        self.path_to_frames = args.load_frames_path
        self.cropPath = args.save_crop_video_path
        self.cropPath_speaker = args.save_crop_video_path_speaker
        self.path_to_track_pckl = args.save_track_pckl_path
        self.path_to_scene_pckl = args.load_scene_pckl_path
        self.path_to_face_pckl = args.load_face_pckl_path

        os.makedirs(self.path_to_track_pckl, exist_ok=True)

        self.video_path_list = []
        self.track_pckl_dir_path_list = []

        self.total_num_list = []
        self.initList()

    def initList(self):
        length = 0
        videos = glob.glob(os.path.join(self.path_to_mp4, "*.mp4"))
        videos.sort()
        print('videos', videos)

        for video in videos:
            # self.frame_dir_path_list.append(video.replace('videos/','videos_25/'))
            di, fl = os.path.split(video)
            base_name, _ = os.path.splitext(fl)
            out_fl = os.path.join(self.path_to_track_pckl, f"{base_name}_scene.pckl")
            self.track_pckl_dir_path_list.append(out_fl)

        self.video_path_list = videos
        self.pckl_dir_path_list = self.track_pckl_dir_path_list
        self.length = len(self.video_path_list)


    def track_shot(self, sceneFaces):
        # CPU: Face tracking
        iouThres = 0.5  # Minimum IOU between consecutive face detections 连续人脸检测之间的最小IOU
        tracks = []  # 创建跟踪列表
        while True:  # 循环处理
            track = []
            for frameFaces in sceneFaces:  # 循环获得每一帧的所有人脸box信息
                for face in frameFaces:  # 获得每一帧的每一个人脸box
                    if track == []:  # 如果track为空，即处理的是第一帧，的第一个人脸box
                        track.append(face)  # 人脸box添加进track
                        frameFaces.remove(face)  # 删除当前帧中添加进track的box
                    elif face['frame'] - track[-1]['frame'] <= self.numFailedDet:  # 前后有人脸box的两帧位置不超过指定数值
                        iou = self.bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
                        if iou > iouThres:
                            track.append(face)
                            frameFaces.remove(face)
                            continue
                    else:
                        break
            if track == []:



                break
            elif len(track) > self.minTrack:
                frameNum = numpy.array([f['frame'] for f in track])
                bboxes = numpy.array([numpy.array(f['bbox']) for f in track])
                frameI = numpy.arange(frameNum[0], frameNum[-1] + 1)
                bboxesI = []
                for ij in range(0, 4):
                    interpfn = interp1d(frameNum, bboxes[:, ij])
                    bboxesI.append(interpfn(frameI))
                bboxesI = numpy.stack(bboxesI, axis=1)
                if max(numpy.mean(bboxesI[:, 2] - bboxesI[:, 0]),
                       numpy.mean(bboxesI[:, 3] - bboxesI[:, 1])) > self.minFaceSize:
                    tracks.append({'frame': frameI, 'bbox': bboxesI})
        return tracks

    def face_track(self, allTracks, scene, faces):     # 面部追踪
        for shot in scene:  # 对每一个场景进行面部追踪
            if shot[1].frame_num - shot[0].frame_num >= self.minTrack:
                allTracks.extend(self.track_shot(faces[shot[0].frame_num:shot[1].frame_num]))
        sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face track and detected %d tracks \r\n" % len(allTracks))
        return allTracks

    def generate_and_save_track_pick(self, idx):
        allTracks, vidTracks = [], []
        video_path = self.video_path_list[idx]    # 视频地址
        frame_path = os.path.join(self.path_to_frames, os.path.splitext(os.path.basename(video_path))[0])
        audio_path = os.path.join(self.path_to_audio, os.path.splitext(os.path.basename(video_path))[0]+'.wav')
        scene_pckl_path = os.path.join(self.path_to_scene_pckl, os.path.splitext(os.path.basename(video_path))[0] + '_scene.pckl') # 视频对应的scene.pckl地址
        face_pckl_path = os.path.join(self.path_to_face_pckl, os.path.splitext(os.path.basename(video_path))[0] + '_face.pckl')  # 视频对应的face.pckl地址
        save_track_pckl_path = os.path.join(self.path_to_track_pckl, os.path.splitext(os.path.basename(video_path))[0] + '_track.pckl')# 保存文件输出地址
        save_crop_video_path = os.path.join(self.cropPath, os.path.splitext(os.path.basename(video_path))[0])
        save_crop_video_path_speaker = os.path.join(self.cropPath_speaker, os.path.splitext(os.path.basename(video_path))[0])
        print('->' * 20, video_path)
        # 检查输出文件夹地址是否存在
        os.makedirs(os.path.dirname(os.path.dirname(save_track_pckl_path)), exist_ok=True)
        os.makedirs(os.path.dirname(save_track_pckl_path), exist_ok=True)
        os.makedirs(save_crop_video_path, exist_ok=True)
        os.makedirs(save_crop_video_path_speaker, exist_ok=True)

        # 读取pckl信息
        scene = self.read_pckl(scene_pckl_path)
        faces = self.read_pckl(face_pckl_path)
        # 人脸追踪
        self.face_track(allTracks, scene, faces)

        # 对追踪结果进行# Face clips cropping	# 面部剪辑裁剪
        for ii, track in tqdm.tqdm(enumerate(allTracks), total=len(allTracks)):
            vidTracks_info, crop_dic = self.crop_video_speaker(track, frame_path, audio_path, os.path.join(save_crop_video_path_speaker, '%05d' % ii))
            vidTracks.append(vidTracks_info)
            self.crop_video(track, frame_path, audio_path, os.path.join(save_crop_video_path, '%05d' % ii), crop_dic)
        # 存储裁剪处理后的跟踪信息tracks.pckl
        with open(save_track_pckl_path, 'wb') as fil:
            pickle.dump(vidTracks, fil)
        sys.stderr.write(time.strftime("%Y-%m-%d %H:%M:%S") + " Face Crop and saved in %s tracks \r\n" % save_crop_video_path)


    def crop_video(self, track, frame_path, audio_path, cropFile, crop_dic):
        # CPU: crop the face clips
        flist = glob.glob(os.path.join(frame_path, '*.jpg'))  # Read the frames
        flist.sort()

        # 计算裁剪中心点和裁剪尺寸
        # 提取所有my和mx值
        my_values = [value[4] for value in crop_dic.values()]
        mx_values = [value[5] for value in crop_dic.values()]
        # 提取所有裁剪信息
        top_values = [value[0] for value in crop_dic.values()]
        bottom_values = [value[1] for value in crop_dic.values()]
        left_values = [value[2] for value in crop_dic.values()]
        right_values = [value[3] for value in crop_dic.values()]

        # 提取pad最大值
        pad_values = max([value[6] for value in crop_dic.values()])

        # 计算my和mx的平均值,作为最终裁剪的中心点
        Centrey = statistics.mean(my_values) if my_values else 0
        Centrex = statistics.mean(mx_values) if mx_values else 0
        # 计算统一的裁剪信息
        top_min = min(top_values)
        bottom_max = max(bottom_values)
        left_min = min(left_values)
        right_max = max(right_values)

        # 计算裁剪框的尺寸,调整裁剪框为正方形
        height = bottom_max - top_min
        width = right_max - left_min
        if height > width:
            width = height
            refer_side = 'h'
        else:   # height < width
            height = width
            refer_side = 'w'

        # 初始化视频写入器，必须使用 H.264 / XVID编码器保存 MP4 文件，帧率为 25，分辨率为 224x224
        vOut = cv2.VideoWriter(cropFile + 't.mp4', cv2.VideoWriter_fourcc(*'XVID'), 25, (width, height))  # Write video
        # dets = {'x': [], 'y': [], 's': []}  # 初始化字典来保存人脸框的中心点和尺寸
        # for det in track['bbox']:  # Read the tracks 遍历track['bbox']，计算人脸框的中心点坐标和大小，并添加到dets中
        #     dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)  # 人脸框的大小
        #     dets['y'].append((det[1] + det[3]) / 2)  # crop center x 人脸框的中心y坐标
        #     dets['x'].append((det[0] + det[2]) / 2)  # crop center y 人脸框的中心x坐标
        # # 使用中值滤波器对检测到的人脸框尺寸和中心点坐标进行平滑处理，减小抖动
        # dets['s'] = signal.medfilt(dets['s'], kernel_size=13)  # Smooth detections
        # dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
        # dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

        # 遍历track['frame']中的每一帧
        for fidx, frame in enumerate(track['frame']):
            # cs = self.cropScale  # 获取裁剪比例
            # bs = dets['s'][fidx]  # Detection box size # 当前帧的人脸框最大半边的尺寸
            # bsi = int(bs * (1 + 2 * cs))  # Pad videos by this amount 	# 扩展后的人脸框大小
            # 读取当前帧图像并进行填充
            image = cv2.imread(flist[frame])
            frame = numpy.pad(image, ((pad_values, pad_values), (pad_values, pad_values), (0, 0)), 'constant', constant_values=(110, 110))
            # 裁剪
            if refer_side == 'h':
                scal_min = int(math.ceil((height-(right_max - left_min)) / 2))
                scal_max = int(math.floor((height-(right_max - left_min)) / 2))
                face = frame[top_min:bottom_max, left_min-scal_min:right_max+scal_max]
            else: # refer_side is 'w'
                scal_min = int(math.ceil((width-(bottom_max - top_min)) / 2))
                scal_max = int(math.floor((width-(bottom_max - top_min)) / 2))
                face = frame[top_min-scal_min:bottom_max+scal_max, left_min:right_max]
            vOut.write(face)

            # 显式删除不再需要的变量以减少内存使用
            if fidx % 100 == 0:
                del image, frame, face
                # 触发垃圾回收
                import gc
                gc.collect()


        # 计算音频的开始和结束时间
        audioTmp = cropFile + '.wav'
        audioStart = (track['frame'][0]) / 25  # 音频开始时间
        audioEnd = (track['frame'][-1] + 1) / 25  # 音频结束时间
        # 释放视频写入器
        vOut.release()

        # 使用ffmpeg提取音频，并保存为.wav文件
        command = ("ffmpeg -y -i %s -async 1 -ac 1 -vn -acodec pcm_s16le -ar 16000 -threads %d -ss %.3f -to %.3f %s -loglevel panic" % \
                   (audio_path, self.nDataLoaderThread, audioStart, audioEnd, audioTmp))
        output = subprocess.call(command, shell=True, stdout=None)  # Crop audio file

        # 读取音频文件
        _, audio = wavfile.read(audioTmp)

        # 使用ffmpeg将裁剪后的视频和提取的音频重新组合，生成最终的视频文件
        # command = ("ffmpeg -y -i %st.avi -i %s -threads %d -c:v copy -c:a copy %s.avi -loglevel panic" % \
        # 		  (cropFile, audioTmp, args.nDataLoaderThread, cropFile)) # Combine audio and video file
        command = ("ffmpeg -y -i %st.mp4 -i %s -threads %d -map 0:v -map 1:a -c:v copy %s.mp4" % \
                   (cropFile, audioTmp, self.nDataLoaderThread, cropFile))  # Combine audio and video file
        output = subprocess.call(command, shell=True, stdout=None)
        # os.remove(cropFile + 't.avi')
        # 删除临时保存的视频文件 ：无音频
        os.remove(cropFile + 't.mp4')
        # 返回包含跟踪信息和处理后轨迹信息的字典
        # return {'track': track, 'proc_track': dets}


    def crop_video_speaker(self, track, frame_path, audio_path, cropFile):

        # CPU: crop the face clips
        flist = glob.glob(os.path.join(frame_path, '*.jpg'))  # Read the frames
        flist.sort()
        # vOut = cv2.VideoWriter(cropFile + 't.avi', cv2.VideoWriter_fourcc(*'XVID'), 25, (224,224))# Write video
        # 初始化视频写入器，必须使用 H.264 / XVID编码器保存 MP4 文件，帧率为 25，分辨率为 224x224
        vOut = cv2.VideoWriter(cropFile + 't.mp4', cv2.VideoWriter_fourcc(*'XVID'), 25, (224, 224))  # Write video
        # vOut = cv2.VideoWriter(cropFile + 't.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 25, (224, 224))  # Write video
        dets = {'x': [], 'y': [], 's': []}  # 初始化字典来保存人脸框的中心点和尺寸
        for det in track['bbox']:  # Read the tracks 遍历track['bbox']，计算人脸框的中心点坐标和大小，并添加到dets中
            dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)  # 人脸框的大小
            dets['y'].append((det[1] + det[3]) / 2)  # crop center x 人脸框的中心y坐标
            dets['x'].append((det[0] + det[2]) / 2)  # crop center y 人脸框的中心x坐标
        # 使用中值滤波器对检测到的人脸框尺寸和中心点坐标进行平滑处理，减小抖动
        dets['s'] = signal.medfilt(dets['s'], kernel_size=13)  # Smooth detections
        dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
        dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

        # 定义一个存储每帧裁剪信息的字典
        crop_dic = {}
        # 遍历track['frame']中的每一帧
        for fidx, frame in enumerate(track['frame']):
            cs = self.cropScale  # 获取裁剪比例
            bs = dets['s'][fidx]  # Detection box size # 当前帧的人脸框大小
            bsi = int(bs * (1 + 2 * cs))  # Pad videos by this amount 	# 扩展后的人脸框大小

            # 读取当前帧图像并进行填充
            image = cv2.imread(flist[frame])
            frame = numpy.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)), 'constant', constant_values=(110, 110))
            # 计算人脸框的中心点坐标
            my = dets['y'][fidx] + bsi  # BBox center Y
            mx = dets['x'][fidx] + bsi  # BBox center X

            # 根据计算出的坐标和大小裁剪人脸区域，并调整尺寸为224x224，写入视频文件vOut
            face = frame[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
            crop_dic[fidx] = [int(my - bs * (1 + 1 * cs)), int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)), int(mx + bs * (1 + cs)), my, mx, bsi]
            vOut.write(cv2.resize(face, (224, 224)))

            # 显式删除不再需要的变量以减少内存使用
            if fidx % 100 == 0:

                del image, frame, face
                # 触发垃圾回收
                import gc
                gc.collect()

            # vOut.write(face)
        # 计算音频的开始和结束时间
        audioTmp = cropFile + '.wav'
        audioStart = (track['frame'][0]) / 25  # 音频开始时间
        audioEnd = (track['frame'][-1] + 1) / 25  # 音频结束时间
        # 释放视频写入器
        vOut.release()

        # 使用ffmpeg提取音频，并保存为.wav文件
        command = ("ffmpeg -y -i %s -async 1 -ac 1 -vn -acodec pcm_s16le -ar 16000 -threads %d -ss %.3f -to %.3f %s -loglevel panic" % \
                   (audio_path, self.nDataLoaderThread, audioStart, audioEnd, audioTmp))
        output = subprocess.call(command, shell=True, stdout=None)  # Crop audio file

        # 读取音频文件
        _, audio = wavfile.read(audioTmp)

        # 使用ffmpeg将裁剪后的视频和提取的音频重新组合，生成最终的视频文件
        # command = ("ffmpeg -y -i %st.avi -i %s -threads %d -c:v copy -c:a copy %s.avi -loglevel panic" % \
        # 		  (cropFile, audioTmp, args.nDataLoaderThread, cropFile)) # Combine audio and video file
        command = ("ffmpeg -y -i %st.mp4 -i %s -threads %d -map 0:v -map 1:a -c:v copy %s.mp4" % \
                   (cropFile, audioTmp, self.nDataLoaderThread, cropFile))  # Combine audio and video file
        output = subprocess.call(command, shell=True, stdout=None)
        # os.remove(cropFile + 't.avi')
        # 删除临时保存的视频文件 ：无音频
        os.remove(cropFile + 't.mp4')
        # 返回包含跟踪信息和处理后轨迹信息的字典
        return {'track': track, 'proc_track': dets}, crop_dic


    def bb_intersection_over_union(self, boxA, boxB, evalCol=False):
        # CPU: IOU Function to calculate overlap between two image
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        if evalCol == True:
            iou = interArea / float(boxAArea)
        else:
            iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou

    def read_pckl(self, pckl_path):
        with open(pckl_path, 'rb') as f:
            data = pickle.load(f)
        return data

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
    parser.add_argument('--load_audio_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_wavs',  # Source Video Roots
                            help='path of the directory for loading audio')
    parser.add_argument('--load_frames_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_frames1',
                        # Source Video Roots
                        help='path of the directory for loading frames')
    parser.add_argument('--save_track_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/track_pckl',    # Saving Roots
                            help='path of the directory for saving frames of videos')
    parser.add_argument('--load_scene_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/scene_pckl',    # Saving Roots
                            help='path of the directory for saving frames of videos')
    parser.add_argument('--load_face_pckl_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/face_pckl_1',    # Saving Roots
                            help='path of the directory for saving frames of videos')
    parser.add_argument('--save_crop_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/cropvideo_2',  # Saving Roots
                        help='path of the directory for saving frames of videos')
    parser.add_argument('--save_crop_video_path_speaker', type=str, default='/Users/ryf/Downloads/work_test/cartoon/cropvideo_speaker_2',  # Saving Roots
                        help='path of the directory for saving frames of videos')
    parser.add_argument('--start_idx', type=int, default=-1,
                        help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000,
                        help='video end index that to be processed')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=1,
                        help='audio sampling rate')

    args = parser.parse_args()
    count = 0

    dataset = FaceTrack(args)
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
        dataset.generate_and_save_track_pick(i)

        time.sleep(1.0)

    print('done')





