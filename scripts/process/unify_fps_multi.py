""""""
#
# TODO: 1. multi processes
#       2. wait for subprocess finish
#       3. sleep some time to lower the io call for storage
#
#
# ----------------------------------------------------------------------------

import os
import glob
import argparse
import subprocess
from torch.utils.data import Dataset, DataLoader
import easydict


class Dataset_(Dataset):
    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        self.video_path_list = []
        self.initList()

    def initList(self):
        videos = glob.glob(os.path.join(self.cfg.load_video_path, "*.mp4"))
        videos.sort()
        self.video_path_list = videos

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, idx):
        return self.video_path_list[idx]


class UnifyFpsCollateFn(object):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg

    def __call__(self, batch, *args, **kwargs):
        if len(batch) == 1:
            self.generate_and_save_video(batch[0])
        else:
            for v in batch:
                self.generate_and_save_video(v)

    def change_video_fps(self, input_path, output_path):
        template = 'ffmpeg -y -i {} -c:v libx264 -r {} {}'
        command = template.format(input_path, self.cfg.fps, output_path)
        subprocess.call(command, shell=True)

    def generate_and_save_video(self, input_path):

        output_path = self.get_save_dir(self.cfg.save_video_path, input_path)  # 保存地址

        print('->' * 20, input_path)
        os.makedirs(os.path.dirname(os.path.dirname(output_path)), exist_ok=True)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        self.change_video_fps(input_path, output_path)

    def get_save_dir(self, save_video_path, input_path):
        path_to_save = save_video_path
        os.makedirs(path_to_save, exist_ok=True)
        di, fl = os.path.split(input_path)
        output_path = os.path.join(path_to_save, fl)
        return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/ori_video',  # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--save_video_path', type=str, default='/Users/ryf/Downloads/work_test/cartoon/25fps_video1',    # Saving Roots
                            help='path of the directory for saving frames of videos')

    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')

    parser.add_argument('--fps', type=int, default=25,
                            help='fps')
    parser.add_argument('--batch_size', type=int, default=1,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=30,
                            help='audio sampling rate')

    args = parser.parse_args()

    cfg = easydict.EasyDict(vars(args))

    # 实例化dataset类
    dataset = Dataset_(cfg)

    # 实例化UnifyFpsCollateFn类
    collate_fn = UnifyFpsCollateFn(cfg)

    # 实例化DataLoader类
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, collate_fn=collate_fn)

    n = len(dataset)
    print('len(dataset) :: ', n)

    for i, _ in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip
        print('-=' * 20, i+1, ' / ', n)

    print('done')


