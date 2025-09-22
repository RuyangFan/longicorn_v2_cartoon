
longicorn
=========


Video spider and downloader.



## get bvid list

rid列表详见：
https://github.com/SocialSisterYi/bilibili-API-collect/blob/master/docs/video/video_zone.md


```
* 人文·历史  history 37      /v/documentary/history     "count": 173766,
https://api.bilibili.com/x/web-interface/newlist?rid=37&type=0&ps=100&pn=1
```

```
cd longicorn/projects/bilibili/

scrapy crawl bililist -a rid=37 -a download_dir=/data/likun/data/data/bilibili/vdlists/rid37 \
  &> /data/likun/data/data/bilibili/vdlists/rid37__down_log.txt

```


## download video

```
cd longicorn/scripts/


python bl_get_list_from_dir.py \
  --input_path /data/likun/data/data/bilibili/vdlists/rid37 \
  --output_file /data/likun/data/data/bilibili/vdlists/rid37__bvid_list.txt



python bl_download_video.py \
  --vid_list_file /data/likun/data/data/bilibili/vdlists/rid37__bvid_list.txt \
  --output_path /data/likun/data/data/bilibili/vddowns/rid37 \
  --mp_number 40 \
  &> /data/likun/data/data/bilibili/vddowns/rid37__down__log.txt


```















```
Video Data Downloaded:
user@192.168.58.238


<< Bilibili >>

* 人文·历史  history 37      /v/documentary/history     "count": 173766,
/data/likun/data/data/bilibili/vdlists/rid37
/data/likun/data/data/bilibili/vdlists/rid37__bvid_list.txt
/data/likun/data/data/bilibili/vddowns/rid37


* 番剧 / 完结动画  "count": 25060,
/data/likun/data/data/bilibili/vdlists/rid32
/data/likun/data/data/bilibili/vdlists/rid32__bvid_list.txt
/data/likun/data/data/bilibili/vddowns/rid32

```
