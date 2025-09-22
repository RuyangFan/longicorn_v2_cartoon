import re


def extract_video_bvids_by_txt(file_path):
    # 用于存储提取到的视频ID的列表
    video_ids = []

    # 打开并读取文件
    with open(file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

        # 正则表达式匹配B站视频ID
        pattern = re.compile(r'BV[0-9A-Za-z]+')

        # 提取每行中的视频ID
        for line in lines:
            match = pattern.search(line)
            if match:
                video_ids.append(match.group(0))

    return video_ids


def extract_video_bvids_by_url(url):
    # 正则表达式匹配B站视频ID
    pattern = re.compile(r'BV[0-9A-Za-z]+')
    match = pattern.search(url)
    return match.group(0)


# 示例使用
if __name__ == "__main__":
    file_path = ''  # 请将此路径替换为实际txt文件路径
    video_ids = extract_video_bvids_by_txt(file_path)
    print(video_ids)
