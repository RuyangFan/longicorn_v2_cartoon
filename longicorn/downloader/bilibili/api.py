""""""
# from: cli.py
import os
import sys
import time

from longicorn.downloader.bilibili.controller import controller


class Bilibili(object):
    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg

        self.co = controller()

        self.init_config()

    def init_config(self):
        config = self.co.ioer.get_default_config()
        config['save_path'] = self.cfg.save_path
        # TODO: other configs
        self.co.downloader.update_config(config)

    def download_cli_by_id(self, vid):
        # 如果是bvid
        if vid[:2] == "BV":
            bvid = vid
            cid_group = self.co.get_cid(bvid)
            # 单p直接下载
            if (len(cid_group) == 1):
                self.p_download(bvid, cid_group)
            # 多p下载
            else:
                # TODO: [=============================================]
                np_download_all(bvid, cid_group)

            ret = [bvid, cid_group]

        # TODO: [=============================================]
        # ep_id
        else:
            spid = vid
            self.co.download_epid_video(spid)

            ret = [spid,]

        return ret

    def p_download(self, bvid, cid_group):
        cid = str(cid_group[0]['cid'])
        title = cid_group[0]['part']
        name = bvid  # NOTE:
        self.co.download_biv_video_dm(bvid, cid, name)


