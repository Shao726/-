import pandas as pd
import torch
import numpy as np

# 加载数据
df = pd.read_csv('C:/Users/24257/Desktop/21data.csv')

# 将DATE列转换为日期时间格式
df['DATE'] = pd.to_datetime(df['DATE'])

# 获取所有站点
stations = df['STATION'].unique()

# 定义要考虑的特征列（除了日期和站点列）
feature_columns = [col for col in df.columns if col not in ['DATE', 'STATION']]

# 构建每个站点每个特征的时间序列数据字典，键为 (站点, 特征) 元组，值为包含缺失值的时间序列
time_series_dict = {}
for station in stations:
    station_data = df[df['STATION'] == station].set_index('DATE').sort_index()
    for feature in feature_columns:
        full_date_range = pd.date_range(start=station_data.index.min(), end=station_data.index.max())
        ts = station_data[feature].reindex(full_date_range)
        time_series_dict[(station, feature)] = ts