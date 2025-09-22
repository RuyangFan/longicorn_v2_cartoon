""""""
import os
import sys
import time
import argparse
import easydict

CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURR_DIR)
sys.path.insert(0, ROOT_DIR)

from longicorn.downloader.bilibili.api import Bilibili
from longicorn.utils.py_mp_util import PrepMPBase


def read_vid_list(list_file):
    with open(list_file, 'r') as inf:
        lines = [line.strip() for line in inf]

    outs = []
    for line in lines:
        if (not line) or (line[0] == '#'):
            continue
        ts = line.split()
        vid = ts[0]
        outs.append(vid)

    return outs


def download_fn(cfg, q, vids):
    bl = Bilibili(cfg)

    for vid in vids:
        print('=>'*20, vid)
        try:
        #if 1:
            ret = bl.download_cli_by_id(vid)
            q.put([0, vid, ret])  # ok
        except Exception as ex:
        #else:
            print('error:', ex)
            q.put([1, vid, str(ex)])  # ng


def save_download_results(res, output_path):
    outs = []
    for r in res:
        line = []
        if r[0] == 0:
            line.append(r[1])
            if len(r[2]) > 1:
                title = r[2][1][0]['part']
                line.append(title)
        elif r[0] == 1:
            line.append('#'+r[1])
            line.append(r[2])

        out = '\t'.join(line)
        outs.append(out)

    out_fl = os.path.join(output_path, 'dn_results.txt')
    with open(out_fl, 'w') as outf:
        outf.write('\n'.join(outs))
        outf.flush()


def main(args):
    os.makedirs(args.output_path, exist_ok=True)

    vids = read_vid_list(args.vid_list_file)
    print(vids[:3])

    cfg = easydict.EasyDict()
    cfg.data_list = vids
    cfg.save_path = args.output_path
    # TODO: other configs
    cfg.mp_fn = download_fn
    cfg.mp_np = args.mp_number

    ps = PrepMPBase(cfg)
    ps.start()
    ps.join()

    res = ps.get_results()
    save_download_results(res, args.output_path)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--vid_list_file", type=str, default="")
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--mp_number", type=int, default=10)
    args = parser.parse_args()

    main(args)
