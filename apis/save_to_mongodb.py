import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
import os
import json
from data_connection.mongodb import MongoConnection

# 指定Stock_Data文件夹的路径（大小写要和实际目录一致，Linux 等区分大小写的系统上 'stock_data' 找不到）
stock_data_path = './apis/Stock_Data'

# 指定包含接口向量化表示的JSON文件路径
vector_json_path = './apis/embeddings_dict.json'

# 创建MongoDB连接
mongo_conn = MongoConnection(db_name='Stock_Data', host='localhost', port=27017)

# 读取接口向量化表示的JSON文件
with open(vector_json_path, 'r') as file:
    vector_data = json.load(file)

# 递归查找所有 interface.json（有的接口在二级子目录里，例如 stock_account_statistics/stock_account_statistics_monthly）。
# 只处理目录里的 interface.json，.DS_Store 之类的文件不会被当成集合名（以 '.' 开头的集合名会让 pymongo 报错）。
for root, dirs, files in sorted(os.walk(stock_data_path)):
    dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__']
    if 'interface.json' not in files:
        continue
    folder_name = os.path.basename(root)
    print(f"Processing folder: {folder_name}")

    # 获取集合
    collection = mongo_conn.get_collection(folder_name)
    print(f"Connected to collection: {collection.name}")

    # 读取JSON文件内容
    with open(os.path.join(root, 'interface.json'), 'r') as file:
        json_data = json.load(file)

    # 遍历JSON数据中的每个字典
    for item in json_data:
        # 将字典转换为MongoDB文档
        document = {
            'interface_name': item['interface_name'],
            'description': item['description'],
            'data_type': item['data_type'],
            'specific_or_all': item['specific_or_all'],
            'frequency': item['frequency'],
            'additional_keywords': item['additional_keywords'],
            'date_type': item['date_type'],
            'listed_country_or_region': item['listed_country_or_region'],
            'folder_name': folder_name
        }

        # 在接口向量化表示的字典中查找对应的向量化值
        if item['interface_name'] in vector_data:
            # 将向量化值添加到文档中作为新字段
            document['vector_value'] = vector_data[item['interface_name']]

        # 按 interface_name 覆盖写入：重复运行脚本不会产生重复文档
        result = collection.replace_one({'interface_name': item['interface_name']}, document, upsert=True)
        print(f"Upserted {item['interface_name']} (matched={result.matched_count})")
