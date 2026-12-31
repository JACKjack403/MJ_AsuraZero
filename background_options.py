"""启动时读取。ASURA_BACKGROUND=0 仅回退画面和后台优化，保留现有决策引擎。"""

import os

ENABLED = os.environ.get("ASURA_BACKGROUND", "1") == "1"
