import os
import sys
import random
import argparse
from tqdm import tqdm
import pickle
from datetime import datetime
from glob import glob
from multiprocessing import Pool

import numpy as np
import cv2
import matplotlib
from PIL import Image
import scipy.ndimage

import ffmpeg


def get_video_info(input_file_path):

    probe = ffmpeg.probe(input_file_path)
    video_stream = next(
        (stream for stream in probe["streams"] if stream["codec_type"] == "video"), None
    )
    frame_rate = float(video_stream["r_frame_rate"].split("/")[0])
    frame_num = int(video_stream["nb_frames"])
    return int(video_stream["height"]), int(video_stream["width"]), frame_rate, frame_num


def multi_preprocess_video(x):
    (iden, output_folder, (height, width, frame_rate, total_frame_num)) = x

    input_file_path = os.path.join(vid_dir, iden + ".mp4")
    os.makedirs(output_folder, exist_ok=True)

    video = cv2.VideoCapture(input_file_path)
    print(iden, frame_rate)

    count = 0
    while True:
        success, frame = video.read()
        if not success:
            break
        file_name = f"{count:0>5}"
        frame_path = os.path.join(output_folder, f"{file_name}.jpg")
        cv2.imwrite(frame_path, frame)
        count += 1

    return None


def preprocess_video_folder(
    reprocessings, multi_processing, option=None, workers=32
):
    print("Preprocess start !!!")
    if option is None:
        option = {} 

    reprocessings.sort()
    multi_output_frame_path_list = [
        os.path.join(saving_dir, iden) for iden in reprocessings
    ]
    multi_vid_info_list = [
        get_video_info(os.path.join(vid_dir, f"{iden}.mp4")) for iden in reprocessings
    ]   # 视频 高，宽，帧率，帧数

    def initializer():
        sys.stdout = open(os.devnull, "w")

    if multi_processing:
        """
        for real running
        """
        pool = Pool(workers)
        total = len(reprocessings)

        with tqdm(total=total) as pbar:
            # pool.imap(multi_preprocess_video, zip(reprocessings, multi_output_frame_path_list, multi_vid_info_list))
            for args in zip(reprocessings, multi_output_frame_path_list, multi_vid_info_list):
                multi_preprocess_video(args)
            pbar.update()

        pool.close()
        pool.join()


def read_file(filepath: os.PathLike):
    """
    Reads a file as a space-separated dataframe, where the first column is the index
    """
    with open(filepath, "r") as f:
        lines = f.read().splitlines()
        lines = [l.split(":")[0] for l in lines]

    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocessor")
    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video', # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--save_images_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_frames', # Saving Roots
                            help='path of the directory for saving frames of videos')

    parser.add_argument("--multi_processing", type=bool, default=True)
    parser.add_argument(
        "--gpu", help="Number of GPUs across which to run in parallel", default=0, type=int
    )
    args = parser.parse_args()

    vid_dir = args.load_video_path
    saving_dir = args.save_images_path

    eval_list = os.listdir(vid_dir)

    process_id = []
    for id_ in tqdm(eval_list):
        id_d = id_[:-4]  # cat .mp4
        try:
            vid = f"{vid_dir}/{id_}"
            height, width, frame_rate, frame_num = get_video_info(vid)
            if frame_num != len(glob(os.path.join(saving_dir, id_d, '*.jpg'))): # 判断所有帧数都被保存
                process_id.append(id_d)
        except Exception as ex:
            print(id_)
            print(ex)

    print(len(process_id))        
    preprocess_video_folder(
        process_id,
        args.multi_processing,
    )
