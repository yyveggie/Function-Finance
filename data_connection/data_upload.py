import json
import requests
from io import BytesIO, StringIO
from pathlib import Path
from datetime import date
import pandas as pd
import numpy as np


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, pd.Timestamp):
            return obj.strftime('%Y-%m-%d %H:%M:%S') if obj is not pd.NaT else None
        elif isinstance(obj, date):
            return obj.strftime('%Y-%m-%d')
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):  # 对 NaN 和 NaT 类型统一处理
            return None
        else:
            return super().default(obj)


LOCAL_DATA_DIR = Path(__file__).resolve().parents[1] / "output" / "data"


def save_to_local(data, file_name):
    """把完整查询结果保存到项目的 output/data/ 目录，返回文件路径。

    替代原来的 upload_to_file_io：不再把用户的查询数据上传到公共文件分享站 file.io
    （其接口也已变化，上传会直接报 JSONDecodeError）。
    """
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        file_name = file_name if file_name.endswith('.json') else file_name + '.json'
        content = json.dumps(data, cls=CustomJSONEncoder, ensure_ascii=False, indent=2)
    elif isinstance(data, bytes):
        content = data.decode('utf-8', errors='replace')
    elif isinstance(data, str):
        content = data
    else:
        raise ValueError("Data must be of type 'bytes', 'str', 'dict' or 'list'")
    path = LOCAL_DATA_DIR / file_name
    path.write_text(content, encoding='utf-8')
    return str(path)


def upload_to_file_io(data, file_name):
    if isinstance(data, bytes):
        file_to_upload = BytesIO(data)
    elif isinstance(data, str):
        file_to_upload = StringIO(data)
    elif isinstance(data, dict):
        json_data = json.dumps(data, cls=CustomJSONEncoder)
        file_name = file_name if file_name.endswith(
            '.json') else file_name + '.json'
        file_to_upload = StringIO(json_data)
    else:
        raise ValueError("Data must be of type 'bytes', 'str' or 'dict'")

    response = requests.post(
        'https://file.io',
        files={'file': (file_name, file_to_upload)}
    )

    if response.status_code == 200:
        response_data = response.json()
        if response_data.get('success'):
            return response_data.get('link')
        else:
            return 'File upload failed at file.io'
    else:
        return 'HTTP request failed with status code ' + str(response.status_code)
