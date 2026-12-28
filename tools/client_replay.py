"""离线抽取固定回归帧。只读指定录屏，不启动游戏或采集设备。"""

from argparse import ArgumentParser
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from window import normalize_client, save


# 同一份 60 fps 录屏的零基帧号，改变剪辑后要重新标注。
ACTIONS = {
    "pon": (2070, 2100, *range(8295, 8330, 5)),
    "chi": (2250, 2280, 3690, 3720, 4020, 4440, 4470, 5010, *range(9240, 9420, 30)),
    "riichi": (4650, 4680, 4710, 4740, *range(6230, 6260, 5)),
    "kan": tuple(range(8935, 8970, 5)),
    "win": tuple(range(11355, 11390, 5)),
}
UNCERTAIN = (6260, 8970, 9420)
EMPTY = (6220, 6265, 8330, 8975, 8980, 11395)
EXCHANGE = {900: 0, 930: 2, 960: 3, 990: 3, 7800: 0, 7860: 1, 7890: 2, 7950: 3}
ROUND = (7320, 7350, 7500, 7560, 7590)
HANDS = (1290, 1320, 1380, 1590, 1650, 1890, 1950, 2010, 4080, 4140,
         4170, 4230, 8670, 8700, 8760, 10290, 10320, 10380)
RIVERS = (1830, 3120, 3900, 6090, 9930, 10980, 12060, 12690)
TRANSITIONS = (670, 1334, 1338, 1346, 1374, 3908, 3924, 3940, 3956, 3996, 4004, 4012, 4016, 4596,
               4826, 4842, 4858, 4874, 4994, 7642,
               9081, 9121, 9125, 9129, 9133, 9141)
# 第二局碰发后的连牌、加杠后的岭上牌和吃八索后的连牌与悬停。
MELDS = (8370, 8376, 8490, 9030, 9051, 9060, 9160, 9180,
         9450, 9461, 9467, 9476, 9485, 9493, 9555)
FRAMES = sorted({*UNCERTAIN, *EMPTY, *EXCHANGE, *ROUND, *HANDS, *RIVERS, *TRANSITIONS, *MELDS}
                .union(*ACTIONS.values()))
# 这七帧供书法字特征提取，验证时单独统计其他帧。
REFERENCES = dict(selected=960, round=7320, skip=6240, riichi=6240,
                  chi=2250, pon=2070, kan=8940, win=11360)


# 固定视频与取样位置便于多次比较同一现场。单张截图无法还原之前连续确认的状态。
def extract(video, directory):
    cap = cv2.VideoCapture(str(video))
    try:
        if (not cap.isOpened() or (cap.get(3), cap.get(4)) != (2560, 1510)
                or abs(cap.get(5) - 60) > .01 or cap.get(7) != 13810):
            raise ValueError("录屏尺寸、帧率或总帧数不符，请重新核对回归帧号")
        directory.mkdir(exist_ok=False, parents=True)
        for i in FRAMES:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i+1:
                raise ValueError(f"无法定位第 {i} 帧")
            save(directory / f"{i}.png", normalize_client(frame))
    finally:
        cap.release()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "client_replay")
    args = parser.parse_args()
    extract(args.video, args.output)
    print(f"已提取 {len(FRAMES)} 帧到 {args.output}")
