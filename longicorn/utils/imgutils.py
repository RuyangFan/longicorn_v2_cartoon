""""""
import os
import sys
import time

import numpy as np

import io
import base64
 
#import av
import cv2
from PIL import ExifTags, Image, ImageOps

# decord


"""
            im = Image.open(f)

                im = im.resize((int(im.width * r), int(im.height * r)))



            im = cv2.imread(f)

                im = cv2.resize(im, (int(im_width * r), int(im_height * r)), interpolation=cv2.INTER_AREA)

            im = cv2.imread(str(im_file))[..., ::-1]  # BGR to RGB

"""


# ======================================

def img_cv2_decode(buf, *args, **kwargs):
    # NOTE: buf should be a bytes-like object is required,
    #       not '_io.BytesIO' itself, and BytesIO should use .getvalue() method
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    #rgb_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def img_cv2_read(imf):
    img = cv2.imread(imf, cv2.IMREAD_COLOR)  # BGR
    return img


def img_cv2_color(img, clr=cv2.COLOR_BGR2RGB):
    img = cv2.cvtColor(img, clr)
    return img


def img_cv2_resize(img, sz):
    img = cv2.resize(img, sz, interpolation=cv2.INTER_LINEAR)
    return img


def img_cv2_circle(img, *args, **kwargs):
    img = cv2.circle(img, *args, **kwargs)
    return img


def img_cv2_flip(img, *args, **kwargs):
    img = cv2.flip(img, *args, **kwargs)
    return img


# from: clip_talk_head.py
def img_crop_rect(refer_img):
    #refer_img = cv2.imread(refer_img_path, cv2.IMREAD_COLOR)
    if refer_img is None:
        failed_imread_img_path_list.append(refer_img_path)
    h, w, _ = refer_img.shape

    refer_length = min(h, w) - min(h, w) % 2
    center_h = h // 2
    center_w = w // 2
    new_x1 = max(center_w - (refer_length // 2), 0)
    new_x2 = min(center_w + (refer_length // 2), w)
    new_y1 = max(center_h - (refer_length // 2), 0)
    new_y2 = min(center_h + (refer_length // 2), h)
    cropped_img = refer_img.copy()[new_y1:new_y2, new_x1:new_x2, :]
    return cropped_img


def img_cv2_to_dnn_img(img):
    img = cv2.dnn.blobFromImage(
        #cv2.resize(image, (300, 300)), 0.007843, (300, 300), 127.5
        cv2.resize(img, (640, 640)), 0.007843, (640, 640), 127.5
        #cv2.resize(img, (64, 64)), 0.007843, (64, 64), 127.5  # for test trans
    )
    return img


def img_cv2_draw_box_label(im, box, label='', color=(200,10,10), txt_color=(10,200,10), lw=3):
    p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
    cv2.rectangle(im, p1, p2, color, thickness=lw, lineType=cv2.LINE_AA)
    if label:
        tf = max(lw - 1, 1)  # font thickness
        w, h = cv2.getTextSize(label, 0, fontScale=lw / 3, thickness=tf)[0]  # text width, height
        outside = p1[1] - h - 3 >= 0  # label fits outside box
        p2 = p1[0] + w, p1[1] - h - 3 if outside else p1[1] + h + 3
        cv2.rectangle(im, p1, p2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(im, label, (p1[0], p1[1] - 2 if outside else p1[1] + h + 2), 0, lw / 3, txt_color,
                    thickness=tf, lineType=cv2.LINE_AA)
    return im


def img_cv2_imwrite(pth, img):
    cv2.imwrite(pth, img)


# ======================================

def img_img_open(imf):
    img = Image.open(imf, mode='r')
    return img


def img_img_decode(buf, *args, **kwargs):
    img = Image.open(io.BytesIO(buf))
    return img


def img_img_resize(img, sz):
    img = img.resize(sz)
    return img


# ======================================

def img_img_to_cv2(img):
    #img = Image.open(imagePath)
    img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    return img


def img_cv2_to_img(img):
    #img = cv2.imread(imagePath)
    img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return img




def img_cv2_crop(img, box):
    ibox = [int(i) for i in box]
    img_res = img[ibox[0]:ibox[2], ibox[1]:ibox[3]]
    return img_res


def img_img_crop(img, ltrb):
    # img = Image.open('x.jpg') 
    #left = 0
    #top = 50
    #right = 510
    #bottom = 292
    # (left, top, right, bottom)

    ltrb = [int(i) for i in ltrb]
    img_res = img.crop(ltrb)
    return img_res





# ================================================================================  # TODO:
# https://blog.csdn.net/xuezhangjun0121/article/details/112391477

"""
>>> 
>>> def read_bin(inf):
...     with open(inf, 'rb') as ii:
...         data = ii.read()
...     return data
... 
>>> 
>>> 
>>> import base64
>>> 
>>> 
>>> img_bin = read_bin(imf)
>>> len(img_bin)
59227
>>> 
>>> img_bin[:10]
b'\xff\xd8\xff\xe0\x00\x10JFIF'
>>> 
>>> 
>>> 
>>> img_b64 = base64.b64encode(img_bin)
>>> len(img_b64)
78972
>>> img_b64[:10]
b'/9j/4AAQSk'
>>> 
>>> img_bin_2 = base64.b64decode(img_b64)
>>> 
>>> len(img_bin_2)
59227
>>> 
>>> img_bin_2[:10]
b'\xff\xd8\xff\xe0\x00\x10JFIF'
>>> 
"""
 
def get_picture_base64_data(image_path):
    with open(image_path, 'rb') as img_obj:
        img_bin = img_obj.read()

    try:
        base64_data = base64.b64encode(img_bin)
    except Exception as ex:
        print(ex)
        base64_data = ''
 
    return base64_data
 

def base64_encode_to_str(img_bin):
    try:
        base64_data = base64.b64encode(img_bin)
    except Exception as ex:
        print(ex)
        base64_data = ''
 
    return base64_data
 
 
def base64_decode_from_str(img_base64_str):
    try:
        decode_str = base64.b64decode(img_base64_str)
    except Exception as ex:
        print(ex)
        decode_str = ''
 
    return decode_str
 
 
def get_picture_base64_data_02(image_path):
    img = Image.open(image_path).convert('RGB')
    output = io.BytesIO()
    img.save(output, format='PNG')
    base64_data = output.getvalue()
 
    return base64_data
 

"""
if __name__ == "__main__":
    img_path = "./demo.jpg"
    # img_path = "./502_01.jpg"
    print(decode_base64_str(get_picture_base64_data(img_path))[:100])
    print(get_picture_base64_data_02(img_path)[:100])
"""





# ================================================================================  # TODO:
# python PIL \opencv \ binary \ base64
# https://blog.csdn.net/cnmnui/article/details/105831908

# 二进制和PIL相互转换
"""
from io import BytesIO
from PIL import Image

with open('picture.jpg', 'rb') as f:
    im = f.read()
# 二进制转PIL
p_img = Image.open(BytesIO(im))   # BytesIO实现了在内存中读写Bytes
print(p_img)  # 输出PIL图片对象
## 输出  ： <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=413x531 at 0x51DB8C8>

# PIL 转二进制
b_img= BytesIO()   # 创建一个空的Bytes对象
p_img.save(b_img, format='jpeg') # 保存为jpg格式
print(type(b_img)) # 输出 二进制io对象
# 输出：<_io.BytesIO object at 0x00000000047C3288>
b_img= b_img.getvalue()  # 获取图片二进制数据
print(type(b_img))
# 输出  <class 'bytes'>
"""

# 二进制和cv2转换
"""
import cv2
with open('picture.jpg', 'rb') as f:
    im = f.read()
c_img = cv2.imdecode(numpy.fromstring(im,"uint8"), 1)  # Bytes 转cv2
print(type(c_img))
# 输出 ：<class 'numpy.ndarray'>

b_img = cv2.imencode('.jpg', c_img)[1].tobytes()       # cv2转Bytes
print(type(b_img))
# 输出 ：<class 'bytes'>

"""

# PIL和base64转换
"""
import base64
import io
from PIL import Image

with open('picture.jpg', 'rb') as f:
    im = f.read()
# base64转PIL
b64_en_img = base64.b64encode(im)   # base64编码
b64_de_img = base64.b64decode(b64_en_img)  # base64解码
b_io_img = BytesIO(b64_de_img)
p_img = Image.open(b_io_img)
print(p_img)
# 输出： <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=413x531 at 0x3B8CB88>

# PIL转base64
b_img = BytesIO()
p_img.save(b_img, format='jpeg')
b_img = b_img.getvalue()
b64_img = base64.b64encode(b_img)
# 输出 <class 'bytes'>

"""

# cv2和base64转换
"""
import base64
import io
import cv2

with open('picture.jpg', 'rb') as f:
    im = f.read()
# base64转cv2
b64_en_img = base64.b64encode(im)   # base64编码
b64_de_img = base64.b64decode(b64_en_img )  # base64解码
np_arr = numpy.fromstring(b64_de_img, numpy.uint8)  # 把字符串转ndarray
c_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
print(type(c_img))
# 输出 <class 'numpy.ndarray'>

# cv2转base64
b64_img = cv2.imencode('.jpg', c_img)[1].tostring() # 把ndarray转换成字符串
b64_img = base64.b64encode(b64_img)
print(type(b64_img))
# 输出 ：<class 'bytes'>

"""

# PIL 和opencv转换
"""
import cv2
from PIL import Image
import numpy

# PIL 转 cv2
p_img= Image.open("picture.jpg")
c_img = cv2.cvtColor(numpy.asarray(p_img), cv2.COLOR_RGB2BGR)
print(type(c_img))  # opencv是以ndarray来读取图片的
# 输出： <class 'numpy.ndarray'>

# opencv转PIL
c_img = cv2.imread("picture.jpg")
p_img= Image.fromarray(cv2.cvtColor(c_img,cv2.COLOR_BGR2RGB))
print(p_img)
# 输出 ： <PIL.Image.Image image mode=RGB size=413x531 at 0x1DC2F08>

"""






# ================================================================================  # TODO:
# https://blog.csdn.net/Together_CZ/article/details/107974509

"""
#!usr/bin/env python
# encoding:utf-8
from __future__ import division
 
'''
__Author__:沂水寒城
功能： Python PIL模块Image对象、字节流对象转二进制字节流
'''
 
 
import io
import os
import requests
from PIL import Image
import matplotlib.pyplot as plt
 
 
def image2Binary():
    '''
    Image对象转化为二进制字节流对象
    '''
    img=Image.open('a.png')
    new=img.crop([0,67,400,340])
    plt.clf()
    plt.figure(figsize=(8,6))
    plt.subplot(1,2,1)
    plt.imshow(img)
    plt.title("original")
    plt.subplot(1,2,2)
    plt.imshow(new)
    plt.title("crop")
    plt.show()
    #图像文件可以从本地静态文件中直接读取为二进制字节流形式
    binary_str=open('a.png','rb').read()
    #已经被Image类读取成为Image对象后也可以转化为二进制字节流形式
    img_byte=io.BytesIO()
    new.save(img_byte,format='PNG')
    binary_str2=img_byte.getvalue()
    return binary_str,binary_str2
 
 
def bytes2Binary():
    '''
    网络字节流数据转化为二进制节流对象
    '''
    url="https://a.png"  #测试图片url
    response=requests.get(url)
    #网络图像字节流数据可以直接被Image类转化为Image对象
    im=Image.open(io.BytesIO(response.content))
    img_byte=io.BytesIO()
    im.save(img_byte,format='PNG')
    binary_str=img_byte.getvalue()
    return binary_str
 

if __name__ == '__main__':
    binary_str,binary_str2=image2Binary()
    binary_str=bytes2Binary()
"""











# =================================================================
# from: processes/precess/prcs_img_ldmk_fa_diff.py

def draw_save_lm_img(img, lm3D, out_path, WH=256, flip=True):
    WH = img.size
    if lm3D.shape[-1] == 3:
        lm3d = (lm3D * WH / 2 + WH / 2).astype(int)
        lm2d = lm3d[:, :2]
    else:
        lm2d = lm3D.astype(int)

    #img = np.ones([WH, WH, 3], dtype=np.uint8) * 255

    #print(out_path)

    for i in range(len(lm2d)):
        x, y = lm2d[i]
        #print('xy', x, y)
        img = cv2.circle(img, center=(x, y), radius=3, color=(0, 0, 0), thickness=-1)

    if flip:
        img = cv2.flip(img, 0)
    else:
        pass

    cv2.imwrite(out_path, img)


def save_lm_img(lm3D, out_path=None, img=None, WH=256, clr=(0, 0, 0), flip=True):
    if lm3D.shape[-1] == 3:
        lm3d = (lm3D * WH / 2 + WH / 2).astype(int)
        lm2d = lm3d[:, :2]
    else:
        lm2d = lm3D.astype(int)

    if img is None:
        img = np.ones([WH, WH, 3], dtype=np.uint8) * 255

    #print(out_path)

    for i in range(len(lm2d)):
        x, y = lm2d[i]
        #print('xy', x, y)
        img = cv2.circle(img, center=(x, y), radius=3, color=clr, thickness=-1)

    if flip:
        img = cv2.flip(img, 0)
    else:
        pass

    if out_path is not None:
        cv2.imwrite(out_path, img)
    else:
        return img


def save_img(img, out_path, flip=False):

    if flip:
        img = cv2.flip(img, 0)
    else:
        pass
    cv2.imwrite(out_path, img)

