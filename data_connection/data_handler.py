import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
from data_connection.data_upload import save_to_local
from crawler import utils
import uuid
import functools
import json
import pandas as pd


# akshare 兼容层：apis/ 下的接口按 2024 年的 akshare 编写，1.20.x 起其中 38 个接口改了名
# （如 stock_zh_a_hist -> stock_zh_a_hist_em）。访问旧名称时按 akshare 自带的 renamed_info() 转到新名称。
# 已被 akshare 移除（无替代名）的 13 个接口仍会报 AttributeError，由上层把错误交给模型说明。
import akshare as _ak

_ak_original_getattr = _ak.__dict__.get("__getattr__")


def _ak_compat_getattr(name):
    info = _ak.renamed_info(name) if "renamed_info" in _ak.__dict__ else None
    if info and info.get("status") == "renamed" and info.get("new_name") in _ak.__dict__:
        return _ak.__dict__[info["new_name"]]
    if _ak_original_getattr is not None:
        return _ak_original_getattr(name)
    raise AttributeError(f"module 'akshare' has no attribute {name!r}")


if _ak_original_getattr is not None and _ak_original_getattr.__name__ != "_ak_compat_getattr":
    _ak.__getattr__ = _ak_compat_getattr


def _save_full_data(data, file_name):
    # 完整数据保存在本地（原来上传到 file.io）；保存失败也不影响把部分数据返回给模型
    try:
        return f"saved locally at {save_to_local(data=data, file_name=file_name)}"
    except Exception as e:
        return f"not saved ({type(e).__name__}: {e})"

def get_max_split(data_dict):
    max_len = 0
    max_split = None
    
    for split, split_dict in data_dict.items():
        # 首先检查 split_dict 是否是字典且包含 "data" 键
        if isinstance(split_dict, dict) and "data" in split_dict:
            # 然后检查 "data" 键对应的值是否是列表
            if isinstance(split_dict["data"], list):
                data_len = len(split_dict["data"])
                if data_len > max_len:
                    max_len = data_len
                    max_split = split
            else:
                print(f"Warning: '{split}' split's 'data' key is not a list")
        else:
            print(f"Warning: '{split}' split does not have 'data' key or is not a dictionary")
    
    return max_split, max_len


def convert_to_json(data, boundary: int=10):
    current_uuid = str(uuid.uuid4())
    if isinstance(data, pd.DataFrame):
        # 将DataFrame中的NaT替换为None
        data = data.replace({pd.NaT: None})
        data_dict = data.to_dict(orient="split")
        if len(data.index) > boundary:
            link = _save_full_data(data_dict, f"request_data_{current_uuid}")
            partial_data = utils.extract_top_x_entries_general(data[:boundary].to_dict(orient="split"), boundary)
            return f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
Here is the data (partial data):
</START>{partial_data}</END>
Full data: {link}
""".strip()
        else:
            return f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
Here is the data:
</START>{data_dict}</END>
""".strip()
    elif isinstance(data, dict):
        max_split, max_len = get_max_split(data)
        if max_len > boundary:
            link = _save_full_data(data, f"request_data_{current_uuid}")
            partial_data = utils.extract_top_x_entries_general(dict(list(data.items())[:boundary]), boundary)
            return f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
Here is the data (partial data):
</START>{partial_data}</END>
Full data: {link}
""".strip()
        else:
            return f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
Here is the data:
</START>{json.dumps(data, ensure_ascii=False)}</END>
""".strip()
    elif isinstance(data, (int, float, list)):
        return f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
Here is the data:
</START>{json.dumps(data, ensure_ascii=False)}</END>
""".strip()
    else:
        try:
            return f"""
I am an AI assistant like you, helping you complete the user's request. This is the data I obtained. Please organize it out and return it to the user.
Here is the data:
</START>{json.dumps(data, ensure_ascii=False)}</END>
""".strip()
        except TypeError:
            return f"Unsupported data type: {type(data)}"


# 装饰器，用于处理大量数据
def handle_large_data(boundary: int=10):
    def decorator_handle_large_data(func):
        @functools.wraps(func)
        def wrapper_handle_large_data(*args, **kwargs):
            # 调用原始函数
            result = func(*args, **kwargs)
            # 使用额外参数调用 convert_to_json
            processed_result = convert_to_json(result, boundary=boundary)
            return processed_result
        return wrapper_handle_large_data
    return decorator_handle_large_data
