""""""

import os
import sys


def write_outs_to_file(outs, out_file):
    with open(out_file, 'w') as outf:
        lines = []
        for out in outs:
            ous = [str(o) for o in out]
            line = ' '.join(ous)
            lines.append(line)
        outf.write('\n'.join(lines))
        outf.flush()


# =============================================================================

def mk_dir(d, mode=493):  # mode: 493 -> 0755
    if not os.path.exists(d):
        os.mkdir(d, mode=mode)


def walk_dir_and_mkdir(root_dir, out_dir, ext='.jpg'):
    outs = []

    r = os.walk(root_dir)

    for dirpath, dirnames, filenames in r:
        if dirnames:
            for d in dirnames:
                in_pth = os.path.join(dirpath, d)
                out_pth = in_pth.replace(root_dir, out_dir)
                mk_dir(out_pth)

        if filenames:
            for f in filenames:
                if f and f.lower().endswith(ext):
                    fl = os.path.join(dirpath, f)
                    outs.append(fl)

    return outs


def walk_dir(root_dir, ext='.jpg'):
    outs = []

    r = os.walk(root_dir)

    for dirpath, dirnames, filenames in r:

        if filenames:
            for f in filenames:
                if f and f.lower().endswith(ext):
                    fl = os.path.join(dirpath, f)
                    outs.append(fl)

    return outs


def list_dir(d, exts=None):
    lst = os.listdir(d)

    r = []
    for s in lst:
        fl, ex = os.path.splitext(s)
        if exts is None or ex in exts:
            #r.append(s)
            r.append(os.path.join(d,s))
        else:
            pass

    return r
