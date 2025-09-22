import scrapy
from scrapy import Spider, Request

from bilibili import settings
from bilibili.items import BilibiliVideoListItem
from utils.util import json2obj


class BilisrchSpider(scrapy.Spider):
    name = "bilisrch"

    allowed_domains = ["bilibili.com"]
    #start_urls = ["https://bilibili.com"]
    start_urls = ["https://search.bilibili.com/all?keyword=%E6%BC%94%E8%AE%B2"]

    ##https://search.bilibili.com/all?keyword=%E6%BC%94%E8%AE%B2&page=2&o=36
    #start_url_tmpl = 'https://search.bilibili.com/all?keyword={keyword}'
    #page_url_tmpL = 'https://search.bilibili.com/all?keyword={keyword}&page={page_n}&o={ps}'

    start_url_tmpl = 'https://search.bilibili.com/video?keyword={keyword}'
    page_url_tmpL = 'https://search.bilibili.com/video?keyword={keyword}&page={page_n}&o={ps}'

    item_starts = '//www.bilibili.com/video/'

    # search: all
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div/div[1]/div/div[2]/div/div/a
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div[1]/div[1]/div/div[2]/div/div/a
    #/html/body/div[3]/div/div[2]/div[2]/div/div
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div/div[1]
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div/div[2]
    #
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div/div[1]/div/div[2]/div/div/a/h3
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div[1]/div[1]/div/div[2]/div/div/a/h3

    # search: video
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div[1]/div[1]/div/div[2]/div/div/a
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div[1]/div[1]/div/div[2]/div/div/a

    # pages
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[3]/div/div/button[9]
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div[2]/div/div/button[9]
    #/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[3]/div/div/button[9]

    #context = response.xpath('/html/head/title/text()')

    # search: all
    #item_a_tmpl = '/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div/div[{i}]/div/div[2]/div/div/a/@href'
    #item_title_tmpl = '/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[2]/div/div[{i}]/div/div[2]/div/div/a/h3/@title'
    #
    # search: video
    item_a_tmpl = '/html/body/div[3]/div/div[2]/div[2]/div/div/div[1]/div[{i}]/div/div[2]/div/div/a/@href'
    item_title_tmpl = '/html/body/div[3]/div/div[2]/div[2]/div/div/div[1]/div[{i}]/div/div[2]/div/div/a/h3/@title'

    pages_cnt_tmpl = '/html/body/div[3]/div/div[2]/div[2]/div/div/div/div[3]/div/div/button[9]/text()'


    def __init__(self, *args, keyword: str=None, ps: int=None, download_dir: str=None, **kwargs):
        """初始化

            Args:
                rid: 区ID，默认76，表示美食区
                ps: 视频列表每页视频数量，默认100
        """

        super().__init__(*args, **kwargs)

        if keyword is None: keyword = '演讲'
        if ps is None: ps = 36
        if download_dir is None: download_dir = settings.get_download_dir()
        self.keyword = keyword
        self.ps = ps
        self.download_dir = download_dir

        self.pages_cnt = 28  #
        self.page_n = 1

        # 视频列表链接模版 （一个参数）
        self.url = self.start_url_tmpl.format(keyword=keyword)
        # 初始链接
        self.start_urls = [self.url]


    def parse(self, response):
        #filename = "bili_search_1.html"
        #open(filename, 'wb').write(response.body)

        """
        # TODO: can NOT get pages
        if self.pages_cnt < 0:
            pc = response.xpath(self.pages_cnt_tmpl)
            print(pc)
            try:
                p = pc.extract()
                pcnt = int(p)
            except Exception as ex:
                print(ex)
                pcnt = -1
            self.pages_cnt = pcnt
            print('pcnt', pcnt)
        """

        for i in range(self.ps+10):
            a = response.xpath(self.item_a_tmpl.format(i=i))
            #print(i, a.extract())

            txt = a.extract()
            if not txt:
                continue

            url = txt[0]
            #print(url)
            if not url.startswith(self.item_starts):
                continue
            
            #print(url)
            bvid = self.get_bvid_from_url(url)
            print(bvid)


            t = response.xpath(self.item_title_tmpl.format(i=i))
            title = t.extract()[0]
            print(title)

            item = BilibiliVideoListItem(
                #aid=aid,
                bvid=bvid,
                #tid=tid,
                #pic=pic,
                title=title,
            )

            yield item


        if self.page_n < self.pages_cnt:
            ps = self.ps * self.page_n
            self.page_n += 1

            url = self.page_url_tmpL.format(keyword=self.keyword,page_n=self.page_n,ps=ps)  # 下一页的页码
            req = Request(url, callback=self.parse)  # 下一页的请求对象
            yield req


    def get_bvid_from_url(self, url):
        ret = url.replace(self.item_starts, "")
        ret = ret.replace('/', '')
        return ret
