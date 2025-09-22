""""""
import os
import sys
import time
import random

import multiprocessing as mp
import multiprocessing.queues


class PrepMPBase(object):
    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg

        self.data_list = cfg.data_list

        self.mp_fn = cfg.mp_fn
        self.mp_np = cfg.mp_np

        self.procs = []

        self.split_data()

        self.q = mp.Queue()

    def split_data(self):
        d = {}
        n = len(self.data_list)
        b = n // self.mp_np
        if n % self.mp_np != 0:
            b += 1
        for i in range(self.mp_np):
            d[i] = self.data_list[i*b:(i+1)*b]
        self.data_dict = d

    def start(self, *args, **kwargs):
        for i in range(self.mp_np):
            worker = mp.Process(
                target=self.mp_fn,
                args=(self.cfg, self.q, self.data_dict[i]))
            worker.daemon = True
            worker.start()
            self.procs.append(worker)

    def join(self):
        for worker in self.procs:
            worker.join()

    def get_results(self):
        outs = []
        while self.q.qsize() > 0:
            ret = self.q.get()
            outs.append(ret)
        return outs
