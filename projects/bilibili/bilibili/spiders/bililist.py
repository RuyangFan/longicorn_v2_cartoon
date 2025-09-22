from scrapy import Spider, Request

from bilibili import settings
from bilibili.items import BilibiliVideoListItem
from utils.util import json2obj


class BilibiliListSpider(Spider):
    # Spider名字
    name = 'bililist'

    #download_dir = settings.get_download_dir()

    # 视频列表链接模版 （三个参数）
    url_fmt = r'https://api.bilibili.com/x/web-interface/newlist?' \
              r'rid={rid}&type=0&ps={ps}&pn={pn}'

    def __init__(self, *args, rid: int=None, ps: int=None, download_dir: str=None, **kwargs):
        """初始化

            Args:
                rid: 区ID，默认76，表示美食区
                ps: 视频列表每页视频数量，默认100
        """

        super().__init__(*args, **kwargs)

        if rid is None: rid = 76
        if ps is None: ps = 100
        if download_dir is None: download_dir = settings.get_download_dir()
        self.rid = rid
        self.ps = ps
        self.download_dir = download_dir

        # 视频列表链接模版 （一个参数）
        self.url = self.url_fmt.format(rid=rid, ps=ps, pn='{}')
        # 初始链接
        self.start_urls = [self.url.format(1)]

    def parse(self, response):
        """页面解析"""

        url = response.url
        pn = int(url.rsplit('=', 1)[-1])  # 视频列表页码

        page = response.body.decode('UTF-8')  # 响应对象中的json文件
        obj = json2obj(page)  # 转成Python对象

        data = obj['data']
        count = data['page']['count']  # 该区当前视频总数
        archives = data['archives']

        for i in archives:

            try:
                aid = i['aid']
                bvid = i['bvid'].strip()

                tid = i['tid']
                pic = i['pic'].strip()
                title = i['title'].strip()
                desc = i['desc'].strip()
                duration = i['duration']
                videos = i['videos']
                pubdate = i['pubdate']

                stat = i['stat']
                view = stat['view']
                danmaku = stat['danmaku']
                reply = stat['reply']
                like = stat['like']
                dislike = stat['dislike']
                coin = stat['coin']
                favorite = stat['favorite']
                share = stat['share']

                cid = i['cid']

                owner = i['owner']
                mid = owner['mid']

                name = owner['name'].strip()
                face = owner['face'].strip()

            except Exception as ex:
                print('-x'*40, ex)
                continue  # next one

            # 封装成Item对象
            item = BilibiliVideoListItem(
                aid=aid,
                bvid=bvid,

                tid=tid,
                pic=pic,
                title=title,
                desc=desc,
                duration=duration,
                videos=videos,
                pubdate=pubdate,

                view=view,
                danmaku=danmaku,
                reply=reply,
                like=like,
                dislike=dislike,
                coin=coin,
                favorite=favorite,
                share=share,

                cid=cid,

                mid=mid,

                name=name,
                face=face,
            )
            yield item

        if pn*self.ps < count:  # 如果当前爬取的视频数量少于视频总数
            url = self.url.format(pn+1)  # 下一页的页码
            req = Request(url, callback=self.parse)  # 下一页的请求对象
            yield req


if __name__=='__main__':
    pass
