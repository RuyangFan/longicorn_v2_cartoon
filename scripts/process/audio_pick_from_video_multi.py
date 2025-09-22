import os
import sys
import glob
import argparse
import subprocess
import easydict
from multiprocessing import Pool
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(CURR_DIR))
sys.path.insert(0, ROOT_DIR)

from longicorn.utils.dirutils import walk_dir_and_mkdir, mk_dir
from longicorn.utils.imgutils import img_cv2_read, img_cv2_resize, img_cv2_imwrite
from longicorn.utils.ffmpeg_utils import video_probe, check_if_video_contain_audio

class PickAuDataset(Dataset):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        self.video_path_list = []
        self.initList()

    def initList(self):
        videos = glob.glob(os.path.join(self.cfg.load_video_path, "*.mp4"))
        videos.sort()
        self.video_path_list = videos
        os.makedirs(self.cfg.save_audio_path, exist_ok=True)

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, idx):
        return self.video_path_list[idx]



class PickAuCollateFn(object):

    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg

    def __call__(self, batch, *args, **kwargs):

        vids_ok = []
        vids_ng = []

        for item in batch:
            status, video_name = self.do_pick_audio(item)
            if status == 0:
                vids_ok.append(video_name)
            else:
                vids_ng.append(video_name)

        return (vids_ok, vids_ng)


    def pick_audio_from_video(self, input_path, output_path, fmt='wav', sr=16000):
        command = f'ffmpeg -y -i {input_path} -acodec pcm_s16le -f s16le -ac 1 -ar {sr} -f {fmt} {output_path}'
        subprocess.call(command, shell=True)


    def do_pick_audio(self, input_path):
        inf = input_path
        print(inf)
        outf = os.path.join(self.cfg.save_audio_path, os.path.basename(inf).replace('.mp4', '.wav'))# 输出文件地址
        if check_if_video_contain_audio(inf):
            self.pick_audio_from_video(inf, outf)
            return 0, inf
        else:
            return -1, inf



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocessor")
    parser.add_argument('--load_video_path', type=str, default='/Users/ryf/Downloads/work_test/test_bilibili/25fps_video',  # Source Video Roots
                        help='path of the directory for loading videos')
    parser.add_argument('--save_audio_path', type=str, default='/Users/ryf/Downloads/work_test/test_bilibili/25fps_wavs-11111',  # Saving Roots
                        help='path of the directory for saving frames of videos')
    parser.add_argument('--start_idx', type=int, default=-1, help='video start index that to be processed')
    parser.add_argument('--end_idx', type=int, default=100000000, help='video end index that to be processed')
    parser.add_argument('--batch_size', type=int, default=20,
                            help='audio sampling rate')
    parser.add_argument('--num_workers', type=int, default=20,
                            help='number of worker processes to use')

    args = parser.parse_args()

    cfg = easydict.EasyDict(vars(args))

    # 实例化dataset类
    dataset = PickAuDataset(cfg)

    # 实例化UnifyFpsCollateFn类
    collate_fn = PickAuCollateFn(cfg)

    # 实例化DataLoader类
    data_loader = DataLoader(dataset=dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False,
                             collate_fn=collate_fn)

    n = len(dataset)
    print('len(dataset) :: ', n)
    status_ok = []
    status_ng = []

    for i, (vids_ok, vids_ng), in enumerate(data_loader):
        if i < args.start_idx or i > args.end_idx:
            continue  # skip
        print('-=' * 20, i + 1, ' / ', n)
        for ok_name in vids_ok:
            status_ok.append(ok_name)
        for ng_name in vids_ng:
            status_ng.append(ng_name)


    if len(status_ok) > 0:
        out_ok_path = os.path.join(cfg.save_audio_path, 'filelists_ok.txt')
        with open(out_ok_path, 'w') as outf:
            outf.write('\n'.join(status_ok))

    if len(status_ng) > 0:
        out_ng_path = os.path.join(cfg.save_audio_path, 'filelists_ng.txt')
        with open(out_ng_path, 'w') as outf:
            outf.write('\n'.join(status_ng))

    print('done')



