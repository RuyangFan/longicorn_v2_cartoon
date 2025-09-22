""""""
import os
import sys
import time
import argparse

import json
import yaml


def list_dir(d, exts=None, do_sort=True):
    lst = os.listdir(d)

    r = []
    for s in lst:
        fl, ex = os.path.splitext(s)
        if exts is None or ex in exts:
            #r.append(s)
            r.append(os.path.join(d,s))
        else:
            pass

    if do_sort:
        r = sorted(r)

    return r


def json_load_from_file(out_path):
    with open(out_path, mode='r', encoding='utf-8') as outf:
        ret = json.load(outf)
    return ret


def main(args):
    lst = list_dir(args.input_path, exts=['.json',])
    print(len(lst), lst[:3])

    outs = []

    for s in lst:
        """
        try:
            item = json_load_from_file(s)
            bvid = item['bvid']
            cid = item['cid']
            title = item['title']
            one = '\t'.join([bvid, str(cid), title])
            outs.append(one)
        except Exception as ex:
            print('xxx', s)
            print(ex)
        """

        dr, fl = os.path.split(s)
        bvid = fl[:-5]
        outs.append(bvid)

    with open(args.output_file, 'w') as outf:
        outf.write('\n'.join(outs))
        outf.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Longicorn")
    parser.add_argument('--input_path', type=str, default='', help='')
    parser.add_argument('--output_file', type=str, default='', help='')
    args = parser.parse_args()

    main(args)
