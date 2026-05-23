import pandas as pd

# 加载数据
df = pd.read_csv('C:/Users/24257/Desktop/21data.csv')

# 将DATE列转换为日期时间格式
df['DATE'] = pd.to_datetime(df['DATE'])

# 获取所有唯一的站点
stations = df['STATION'].unique()

# 生成所有日期和站点的组合
all_combinations = pd.MultiIndex.from_product([df['DATE'].unique(), stations], names=['DATE', 'STATION'])

# 将原数据转换为以DATE和STATION为索引的DataFrame
indexed_df = df.set_index(['DATE', 'STATION'])

# 找出缺失的组合
missing_combinations = all_combinations.difference(indexed_df.index)

# 将缺失的组合转换为DataFrame
missing_df = pd.DataFrame(list(missing_combinations), columns=['DATE', 'STATION'])

# 按STATION列进行分组，将每个站点对应的DATE列转换为列表
result = missing_df.groupby('STATION')['DATE'].apply(list).reset_index()

print('每个站点缺少数据的日期：')
print(result)