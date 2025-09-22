
```
(vdigiman) user@8a100svr3:~/lk/proj/mypj/longicorn/scripts$ python bl_download_video.py --help
usage: bl_download_video.py [-h] [--config CONFIG] [--vid_list_file VID_LIST_FILE] [--output_path OUTPUT_PATH] [--mp_number MP_NUMBER]

options:
  -h, --help            show this help message and exit
  --config CONFIG
  --vid_list_file VID_LIST_FILE
  --output_path OUTPUT_PATH
  --mp_number MP_NUMBER


```
```

python bl_download_video.py \
  --vid_list_file bl_vids_1.txt \
  --output_path /data/likun/data/data/bilibili/down_1 \
  --mp_number 3


python bl_download_video.py \
  --vid_list_file bl_vids_1.txt \
  --output_path /data/likun/data/data/bilibili/down_1_2 \
  --mp_number 3


```








```


python bl_get_list_from_dir.py \
  --input_path /data/likun/data/data/bilibili/vdlists/rid37 \
  --output_file /data/likun/data/data/bilibili/vdlists/rid37__bvid_list.txt


python bl_download_video.py \
  --vid_list_file /data/likun/data/data/bilibili/vdlists/rid37__bvid_list.txt \
  --output_path /data/likun/data/data/bilibili/vddowns/rid37 \
  --mp_number 40 \
  &> /data/likun/data/data/bilibili/vddowns/rid37__down__log.txt

#### TODO: continue

```





```

python bl_get_list_from_dir.py \
  --input_path /data/likun/data/data/bilibili/vdlists/rid32 \
  --output_file /data/likun/data/data/bilibili/vdlists/rid32__bvid_list.txt



python bl_download_video.py \
  --vid_list_file /data/likun/data/data/bilibili/vdlists/rid32__bvid_list.txt \
  --output_path /data/likun/data/data/bilibili/vddowns/rid32 \
  --mp_number 40 \
  &> /data/likun/data/data/bilibili/vddowns/rid32__down__log.txt


```





```

python bl_get_list_from_dir.py \
  --input_path /data/likun/data/data/bilibili/vdlists/speech_1 \
  --output_file /data/likun/data/data/bilibili/vdlists/speech_1__bvid_list.txt



python bl_download_video.py \
  --vid_list_file /data/likun/data/data/bilibili/vdlists/speech_1__bvid_list.txt \
  --output_path /data/likun/data/data/bilibili/vddowns/speech_1 \
  --mp_number 40 \
  &> /data/likun/data/data/bilibili/vddowns/speech_1__down__log.txt


```


