""""""

## pick audio
# ffmpeg -i input.mp4 -vn -c:a copy output.aac
# ffmpeg -i input.mp4 -vn -b:a 128k -ar 44k -c:a mp3 output.mp3
# ffmpeg -i chase.mkv -f mp3 -b:a 192k -ar 44100 -ac 2 -acodec libmp3lame -y chase.mp3

# ---- oooo ----
# ffmpeg -i 123.mp4 -acodec pcm_s16le -f s16le -ac 1 -ar 16000 -f wav 123.wav

## pick pure video
# ffmpeg -i input.mp4 -an -c:v copy output.mp4

#
# ------------------------------------------------------------------------------------
#
# TODO:
#   1. filter out videos those have no audio  (by: ffmpeg get_info)
#
#
#
# ------------------------------------------------------------------------------------

import os
import sys
import time
import argparse
import subprocess

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(CURR_DIR))
sys.path.insert(0, ROOT_DIR)

from longicorn.utils.dirutils import walk_dir_and_mkdir, mk_dir
from longicorn.utils.imgutils import img_cv2_read, img_cv2_resize, img_cv2_imwrite
from longicorn.utils.ffmpeg_utils import video_probe, check_if_video_contain_audio


def pick_audio_from_video(input_path, output_path, fmt='wav', sr=16000):
    command = f'ffmpeg -i {input_path} -acodec pcm_s16le -f s16le -ac 1 -ar {sr} -f {fmt} {output_path}'
    subprocess.call(command, shell=True)


def do_pick_audio(di, do):
    vids = walk_dir_and_mkdir(di, do, ext='.mp4')

    vids = sorted(vids)

    vids_ok = []
    vids_ng = []

    for inf in vids:
        print(inf)
        outf = inf.replace(di, do)
        outf = outf.replace('.mp4', '.wav')
        if check_if_video_contain_audio(inf):
            pick_audio_from_video(inf, outf)
            vids_ok.append(inf)
            time.sleep(0.5)
        else:
            vids_ng.append(inf)

    return vids_ok, vids_ng


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocessor")
    parser.add_argument('--load_video_path', type=str, default='/data/bilibili/25fps_video', # Source Video Roots
                            help='path of the directory for loading videos')
    parser.add_argument('--save_audio_path', type=str, default='/data/bilibili/25fps_wavs', # Saving Roots
                            help='path of the directory for saving frames of videos')

    # TODO: fmt / sr

    parser.add_argument("--multi_processing", type=bool, default=True)
    parser.add_argument(
        "--gpu", help="Number of GPUs across which to run in parallel", default=0, type=int
    )
    args = parser.parse_args()

    mk_dir(args.save_audio_path)

    vids_ok, vids_ng = do_pick_audio(args.load_video_path, args.save_audio_path)

    if len(vids_ok) > 0:
        out_ok_path = os.path.join(args.save_audio_path, 'filelists_ok.txt')
        with open(out_ok_path, 'w') as outf:
            outf.write('\n'.join(vids_ok))

    if len(vids_ng) > 0:
        out_ng_path = os.path.join(args.save_audio_path, 'filelists_ng.txt')
        with open(out_ng_path, 'w') as outf:
            outf.write('\n'.join(vids_ng))
