import os
import sys
import torch
import numpy as np
import cv2
CURR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(CURR_DIR)))))
sys.path.insert(0, CURR_DIR)
PATH_WEIGHT = os.path.join(ROOT_DIR, 'weights/xs/xs_mixdata_finetuned_stage3.pth')  # set the model .pth path
from longicorn.models.data.faceDetector.s3fd.box_utils import nms_
from dass_det.models.yolox import YOLOX
from dass_det.models.yolo_head import YOLOXHead
from dass_det.models.yolo_head_stem import YOLOXHeadStem
from dass_det.models.yolo_pafpn import YOLOPAFPN
from dass_det.data.data_augment import ValTransform
from dass_det.utils import postprocess

torch.backends.cudnn.benchmark = True

img_mean = np.array([104., 117., 123.])[:, np.newaxis, np.newaxis].astype('float32')


class DASSDET():

    def __init__(self, device=None):
        self.device = device
        self.mode = 1
        self.inc_postproc = True
        # set to 0.33, 0.375 if model size is xs, set 1.33, 1.25 if model size is xl
        self.depth, self.width = 0.33, 0.375
        self.resize_size = (640, 640)
        self.conf_thold = 0.55
        self.nms_thold = 0.4

        self.model = YOLOX(backbone=YOLOPAFPN(depth=self.depth, width=self.width),
                      head_stem=YOLOXHeadStem(width=self.width),
                      face_head=YOLOXHead(1, width=self.width),
                      body_head=YOLOXHead(1, width=self.width)).to(self.device)

        # d = torch.load(PATH_WEIGHT, map_location=torch.device('cpu'))
        d = torch.load(PATH_WEIGHT, map_location=self.device)
        if "teacher_model" in d:
            self.model.load_state_dict(d["teacher_model"], strict=False)
        else:
            self.model.load_state_dict(d["model"], strict=False)

        # model = model.eval().cuda()
        self.model = self.model.eval()
        self.transform = ValTransform()


    def detect_faces(self, imgs):
        h, w, c = imgs.shape
        imgs, labels = self.transform(imgs, None, self.resize_size)
        sizes = [h, w]
        scale = min(self.resize_size[0] / h, self.resize_size[1] / w)
        # img_cu = torch.Tensor(imgs).unsqueeze(0).cuda()
        # img_cu = torch.Tensor(imgs).unsqueeze(0).cpu()
        img_cu = torch.Tensor(imgs).unsqueeze(0).to(self.device)
        bboxes = np.empty(shape=(0, 5))
        with torch.no_grad():
            face_preds, body_preds = self.model(img_cu, self.mode)

            if self.inc_postproc:

                if self.mode == 0:
                    face_preds = postprocess(face_preds, 1, self.conf_thold, self.nms_thold)[0]
                    body_preds = postprocess(body_preds, 1, self.conf_thold, self.nms_thold)[0]
                elif self.mode == 1:
                    face_preds = postprocess(face_preds, 1, self.conf_thold, self.nms_thold)[0]
                else:
                    body_preds = postprocess(body_preds, 1, self.conf_thold, self.nms_thold)[0]
        # return face_preds
        if face_preds != None:
            face_preds[:, :4] /= scale
            face_preds[:, 0] = torch.max(face_preds[:, 0], torch.zeros(face_preds.shape[0]).to(self.device))
            face_preds[:, 1] = torch.max(face_preds[:, 1], torch.zeros(face_preds.shape[0]).to(self.device))
            face_preds[:, 2] = torch.min(face_preds[:, 2], torch.zeros(face_preds.shape[0]).fill_(sizes[1]).to(self.device))
            face_preds[:, 3] = torch.min(face_preds[:, 3], torch.zeros(face_preds.shape[0]).fill_(sizes[0]).to(self.device))
            bboxes = np.vstack((bboxes, face_preds.cpu()))
        return bboxes


    # def detect_faces(self, image, conf_th=0.8, scales=[1]):
    #
    #     w, h = image.shape[1], image.shape[0]
    #
    #     bboxes = np.empty(shape=(0, 5))
    #
    #     with torch.no_grad():
    #         for s in scales:
    #             scaled_img = cv2.resize(image, dsize=(0, 0), fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    #
    #             scaled_img = np.swapaxes(scaled_img, 1, 2)
    #             scaled_img = np.swapaxes(scaled_img, 1, 0)      # 维度变换
    #             scaled_img = scaled_img[[2, 1, 0], :, :]        # RGB——BGR
    #             scaled_img = scaled_img.astype('float32')       # float32
    #             scaled_img -= img_mean                          # 归一化
    #             scaled_img = scaled_img[[2, 1, 0], :, :]        # BGR——RGB
    #             x = torch.from_numpy(scaled_img).unsqueeze(0).to(self.device)   # 转换为 PyTorch 张量并添加批次维度
    #             # y = self.net(x)
    #             face_preds, body_preds = self.model(x, self.mode)
    #             detections = face_preds.data
    #             scale = torch.Tensor([w, h, w, h])
    #
    #             for i in range(detections.size(1)):
    #                 j = 0
    #                 while detections[0, i, j, 0] > conf_th:
    #                     score = detections[0, i, j, 0]
    #                     pt = (detections[0, i, j, 1:] * scale).cpu().numpy()
    #                     bbox = (pt[0], pt[1], pt[2], pt[3], score)
    #                     bboxes = np.vstack((bboxes, bbox))
    #                     j += 1
    #
    #         keep = nms_(bboxes, 0.1)
    #         bboxes = bboxes[keep]
    #
    #     return bboxes
