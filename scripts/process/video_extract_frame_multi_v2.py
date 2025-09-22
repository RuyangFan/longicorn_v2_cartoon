import os
import cv2
import glob
import argparse
import ffmpeg
import easydict
# from glob import glob
from torch.utils.data import Dataset, DataLoader



# 定义Dataset
class ExtFrameDataset(Dataset):
    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        self.video_path_list = []
        self.initList()

    def initList(self):
        videos = glob.glob(os.path.join(self.cfg.load_video_path, "*.mp4"))
        videos.sort()
        self.video_path_list = videos
        os.makedirs(self.cfg.save_images_path, exist_ok=True)

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, idx):
        return self.video_path_list[idx]


# 定义CollateFn

class ExtFrameCollateFn(object):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg

    def __call__(self, batch, *args, **kwargs):
        if len(batch) == 1:
            self.preprocess_video(batch[0])
        else:
            for v in batch:
                self.preprocess_video(v)

    # 获取视频信息
    def get_video_info(self, input_file_path):

        probe = ffmpeg.probe(input_file_path)
        video_stream = next(
            (stream for stream in probe["streams"] if stream["codec_type"] == "video"), None
        )
        frame_rate = float(video_stream["r_frame_rate"].split("/")[0])
        frame_num = int(video_stream["nb_frames"])
        return int(video_stream["height"]), int(video_stream["width"]), frame_rate, frame_num

    # 从给定的视频文件中提取每一帧并将其保存为图像文件
    def preprocess_video(self, input_path):

        iden, output_folder = self.get_save_dir(input_path)
        os.makedirs(output_folder, exist_ok=True)

        height, width, frame_rate, total_frame_num = self.get_video_info(input_path)
        video = cv2.VideoCapture(input_path)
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

    def get_save_dir(self, input_path):
        path_to_save = self.cfg.save_images_path
        di, fl = os.path.split(input_path)
        output_path = os.path.join(path_to_save, fl[:-4])
        return fl[:-4], output_path


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocessor")
    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video1', # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--save_images_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_frames1', # Saving Roots
                            help='path of the directory for saving frames of videos')
    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')
    parser.add_argument('--batch_size', type=int, default=24,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=40,
                            help='audio sampling rate')

    args = parser.parse_args()

    cfg = easydict.EasyDict(vars(args))


    # 实例化dataset类
    dataset = ExtFrameDataset(cfg)

    # 实例化UnifyFpsCollateFn类
    collate_fn = ExtFrameCollateFn(cfg)

    # 实例化DataLoader类
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, collate_fn=collate_fn)

    n = len(dataset)
    print('len(dataset) :: ', n)

    for i, _ in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip
        print('-=' * 20, i+1, ' / ', n)

    print('done')
