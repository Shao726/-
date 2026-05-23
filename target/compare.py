import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 不指定具体字体，使用系统默认支持中文的字体
plt.rcParams["font.family"] = ["sans-serif"]
plt.rcParams["font.sans-serif"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 加载数据
original_path = r'C:/Users/24257/Desktop/21data.csv'
imputed_path = r'C:/Users/24257/Desktop/21data_imputed.csv'


def load_data(original_path, imputed_path):
    """加载原始数据和补全后数据"""
    # 加载原始数据
    df_original = pd.read_csv(original_path)
    print(f"原始数据基本信息：")
    df_original.info()

    # 加载补全后数据
    df_imputed = pd.read_csv(imputed_path)
    print(f"\n补全后数据基本信息：")
    df_imputed.info()

    # 转换日期格式
    if 'DATE' in df_original.columns and 'DATE' in df_imputed.columns:
        df_original['DATE'] = pd.to_datetime(df_original['DATE'])
        df_imputed['DATE'] = pd.to_datetime(df_imputed['DATE'])

        # 提取时间特征
        for df in [df_original, df_imputed]:
            df['YEAR'] = df['DATE'].dt.year
            df['MONTH'] = df['DATE'].dt.month
            df['DAY'] = df['DATE'].dt.day
            df['DAY_OF_WEEK'] = df['DATE'].dt.dayofweek  # 0=周一，6=周日

    return df_original, df_imputed


def data_quality_comparison(df_original, df_imputed, feature_columns):
    """数据质量对比分析"""
    print("\n===== 数据质量对比分析 =====")

    # 1. 缺失值统计对比
    missing_before = df_original[feature_columns].isna().sum()
    missing_after = df_imputed[feature_columns].isna().sum()
    missing_reduction = (missing_before - missing_after) / missing_before * 100

    print("\n缺失值数量对比：")
    missing_comparison = pd.DataFrame({
        '特征': feature_columns,
        '补全前缺失值': missing_before,
        '补全后缺失值': missing_after,
        '减少比例(%)': missing_reduction
    })
    print(missing_comparison)

    # 2. 数据完整性验证
    stations_original = df_original['STATION'].unique()
    stations_imputed = df_imputed['STATION'].unique()

    print(f"\n原始数据站点数：{len(stations_original)}")
    print(f"补全后数据站点数：{len(stations_imputed)}")

    # 3. 时间连续性对比
    time_gaps_original = {}
    time_gaps_imputed = {}

    for station in stations_original:
        # 原始数据时间间隙
        station_data = df_original[df_original['STATION'] == station].sort_values('DATE')
        date_diff = station_data['DATE'].diff().dt.days
        gaps = date_diff[date_diff > 1]
        if not gaps.empty:
            time_gaps_original[station] = gaps

        # 补全后数据时间间隙
        station_data_imputed = df_imputed[df_imputed['STATION'] == station].sort_values('DATE')
        date_diff_imputed = station_data_imputed['DATE'].diff().dt.days
        gaps_imputed = date_diff_imputed[date_diff_imputed > 1]
        if not gaps_imputed.empty:
            time_gaps_imputed[station] = gaps_imputed

    print(f"原始数据存在时间间隙的站点数量：{len(time_gaps_original)}")
    print(f"补全后数据存在时间间隙的站点数量：{len(time_gaps_imputed)}")

    # 4. 异常值检测对比（以PRCP为例）
    if 'PRCP' in feature_columns:
        # 获取非缺失值的索引
        valid_idx = df_original['PRCP'].notna()

        # 原始数据异常值
        z_scores_original = np.abs(stats.zscore(df_original['PRCP'][valid_idx]))
        outliers_original = df_original.loc[valid_idx, 'PRCP'][z_scores_original > 3]

        # 补全后数据异常值
        valid_idx_imputed = df_imputed['PRCP'].notna()
        z_scores_imputed = np.abs(stats.zscore(df_imputed['PRCP'][valid_idx_imputed]))
        outliers_imputed = df_imputed.loc[valid_idx_imputed, 'PRCP'][z_scores_imputed > 3]

        print(f"\n原始数据降水量异常值数量：{len(outliers_original)}")
        print(f"补全后数据降水量异常值数量：{len(outliers_imputed)}")

    # 5. 可视化缺失值对比
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    missing_before.plot(kind='bar', color='red', alpha=0.7)
    plt.title('补全前缺失值数量')
    plt.ylabel('缺失值数量')
    plt.xticks(rotation=45)

    plt.subplot(1, 2, 2)
    missing_after.plot(kind='bar', color='green', alpha=0.7)
    plt.title('补全后缺失值数量')
    plt.ylabel('缺失值数量')
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig('missing_values_comparison.png')
    plt.close()

    return missing_comparison


def statistical_feature_comparison(df_original, df_imputed, feature_columns):
    """统计特征对比分析"""
    print("\n===== 统计特征对比分析 =====")

    # 1. 整体统计描述对比
    stats_original = df_original[feature_columns].describe()
    stats_imputed = df_imputed[feature_columns].describe()

    print("\n补全前统计描述：")
    print(stats_original)

    print("\n补全后统计描述：")
    print(stats_imputed)

    # 2. 均值和标准差变化
    mean_diff = (stats_imputed.loc['mean'] - stats_original.loc['mean']) / stats_original.loc['mean'] * 100
    std_diff = (stats_imputed.loc['std'] - stats_original.loc['std']) / stats_original.loc['std'] * 100

    print("\n均值变化百分比：")
    print(mean_diff)

    print("\n标准差变化百分比：")
    print(std_diff)

    # 3. 可视化统计特征对比
    for feature in feature_columns:
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        # 指定bins参数，避免创建过大的数组
        sns.histplot(df_original[feature].dropna(), kde=True, color='red', alpha=0.5, label='补全前', bins=50)
        sns.histplot(df_imputed[feature].dropna(), kde=True, color='green', alpha=0.5, label='补全后', bins=50)
        plt.title(f'{feature} 分布对比')
        plt.legend()

        plt.subplot(1, 2, 2)
        sns.boxplot(data=[df_original[feature].dropna(), df_imputed[feature].dropna()])
        plt.xticks([0, 1], ['补全前', '补全后'])
        plt.title(f'{feature} 箱线图对比')

        plt.tight_layout()
        plt.savefig(f'{feature}_distribution_comparison.png')
        plt.close()

    # 4. 相关性矩阵对比
    plt.figure(figsize=(16, 7))

    plt.subplot(1, 2, 1)
    corr_original = df_original[feature_columns].corr()
    sns.heatmap(corr_original, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('补全前相关性矩阵')

    plt.subplot(1, 2, 2)
    corr_imputed = df_imputed[feature_columns].corr()
    sns.heatmap(corr_imputed, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('补全后相关性矩阵')

    plt.tight_layout()
    plt.savefig('correlation_matrix_comparison.png')
    plt.close()

    return stats_original, stats_imputed, mean_diff, std_diff


def spatiotemporal_comparison(df_original, df_imputed, feature_columns):
    """时空特征对比分析"""
    print("\n===== 时空特征对比分析 =====")

    # 1. 时间维度对比（以月平均降水量为例）
    if 'PRCP' in feature_columns and 'MONTH' in df_original.columns:
        # 计算月平均降水量
        monthly_prcp_original = df_original.groupby('MONTH')['PRCP'].mean()
        monthly_prcp_imputed = df_imputed.groupby('MONTH')['PRCP'].mean()

        plt.figure(figsize=(12, 6))
        plt.plot(monthly_prcp_original.index, monthly_prcp_original, 'ro-', label='补全前')
        plt.plot(monthly_prcp_imputed.index, monthly_prcp_imputed, 'go-', label='补全后')
        plt.title('月平均降水量对比')
        plt.xlabel('月份')
        plt.ylabel('降水量(mm)')
        plt.xticks(range(1, 13))
        plt.legend()
        plt.grid(True)
        plt.savefig('monthly_precipitation_comparison.png')
        plt.close()

        # 计算差异
        monthly_diff = monthly_prcp_imputed - monthly_prcp_original
        print("\n月平均降水量差异：")
        print(monthly_diff)

    # 2. 空间维度对比（站点间比较）
    if 'STATION' in df_original.columns and 'PRCP' in feature_columns:
        # 计算各站点年平均降水量
        station_prcp_original = df_original.groupby('STATION')['PRCP'].mean()
        station_prcp_imputed = df_imputed.groupby('STATION')['PRCP'].mean()

        plt.figure(figsize=(12, 6))
        x = range(len(station_prcp_original.index))
        width = 0.35

        plt.bar(x, station_prcp_original, width, label='补全前', color='red', alpha=0.7)
        plt.bar([i + width for i in x], station_prcp_imputed, width, label='补全后', color='green', alpha=0.7)

        plt.title('各站点年平均降水量对比')
        plt.xlabel('站点')
        plt.ylabel('年平均降水量(mm)')
        plt.xticks([i + width / 2 for i in x], station_prcp_original.index, rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig('station_precipitation_comparison.png')
        plt.close()

        # 计算差异
        station_diff = station_prcp_imputed - station_prcp_original
        print("\n各站点年平均降水量差异：")
        print(station_diff)

    # 3. 季节性分析
    if 'PRCP' in feature_columns and 'YEAR' in df_original.columns and 'MONTH' in df_original.columns:
        # 计算季节降水量（假设12-2月为冬季，3-5月为春季，6-8月为夏季，9-11月为秋季）
        season_map = {12: '冬季', 1: '冬季', 2: '冬季',
                      3: '春季', 4: '春季', 5: '春季',
                      6: '夏季', 7: '夏季', 8: '夏季',
                      9: '秋季', 10: '秋季', 11: '秋季'}

        for df, label in zip([df_original, df_imputed], ['补全前', '补全后']):
            df['SEASON'] = df['MONTH'].map(season_map)
            season_prcp = df.groupby('SEASON')['PRCP'].mean()

            plt.figure(figsize=(8, 5))
            season_prcp.plot(kind='bar', color='skyblue')
            plt.title(f'{label} 季节降水量对比')
            plt.xlabel('季节')
            plt.ylabel('平均降水量(mm)')
            plt.xticks(rotation=0)
            plt.tight_layout()
            plt.savefig(f'seasonal_precipitation_{label}.png')
            plt.close()

    return monthly_diff if 'PRCP' in feature_columns else None, station_diff if 'STATION' in df_original.columns else None


def model_performance_comparison(df_original, df_imputed, feature_columns, target_column='PRCP'):
    """模型性能对比分析"""
    print("\n===== 模型性能对比分析 =====")

    if target_column not in feature_columns:
        print(f"目标列 '{target_column}' 不在特征列中，跳过模型性能对比")
        return None, None

    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor

    # 选择与降水预测相关的特征（可根据实际情况调整）
    selected_features = ['TEMP', 'DEWP', 'SLP', 'WDSP', 'MXSPD', 'GUST']
    selected_features = [f for f in selected_features if f in feature_columns]

    if not selected_features:
        print("没有找到合适的特征列用于模型性能对比")
        return None, None

    # 模型评估函数
    def evaluate_model(df, name):
        # 移除缺失值
        valid_data = df.dropna(subset=selected_features + [target_column])

        X = valid_data[selected_features]
        y = valid_data[target_column]

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 训练随机森林模型
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # 预测
        y_pred = model.predict(X_test)

        # 评估指标
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\n{name} 数据模型评估指标：")
        print(f"均方误差 (MSE): {mse:.4f}")
        print(f"平均绝对误差 (MAE): {mae:.4f}")
        print(f"决定系数 (R²): {r2:.4f}")

        return {
            'model': model,
            'metrics': {'MSE': mse, 'MAE': mae, 'R²': r2},
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }

    # 评估原始数据模型性能
    original_results = evaluate_model(df_original, "原始")

    # 评估补全后数据模型性能
    imputed_results = evaluate_model(df_imputed, "补全后")

    # 可视化预测结果对比
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.scatter(original_results['y_test'], original_results['y_pred'], alpha=0.5)
    plt.plot([original_results['y_test'].min(), original_results['y_test'].max()],
             [original_results['y_test'].min(), original_results['y_test'].max()], 'r--')
    plt.title('原始数据降水预测结果')
    plt.xlabel('实际降水量')
    plt.ylabel('预测降水量')

    plt.subplot(1, 2, 2)
    plt.scatter(imputed_results['y_test'], imputed_results['y_pred'], alpha=0.5)
    plt.plot([imputed_results['y_test'].min(), imputed_results['y_test'].max()],
             [imputed_results['y_test'].min(), imputed_results['y_test'].max()], 'r--')
    plt.title('补全后数据降水预测结果')
    plt.xlabel('实际降水量')
    plt.ylabel('预测降水量')

    plt.tight_layout()
    plt.savefig('prediction_comparison.png')
    plt.close()

    # 对比模型性能提升
    if original_results and imputed_results:
        mse_improvement = (original_results['metrics']['MSE'] - imputed_results['metrics']['MSE']) / \
                          original_results['metrics']['MSE'] * 100
        mae_improvement = (original_results['metrics']['MAE'] - imputed_results['metrics']['MAE']) / \
                          original_results['metrics']['MAE'] * 100
        r2_improvement = (imputed_results['metrics']['R²'] - original_results['metrics']['R²']) / \
                         original_results['metrics']['R²'] * 100 if original_results['metrics']['R²'] != 0 else float(
            'inf')

        print("\n模型性能提升：")
        print(f"MSE 改善: {mse_improvement:.2f}%")
        print(f"MAE 改善: {mae_improvement:.2f}%")
        print(f"R² 改善: {r2_improvement:.2f}%")

    return original_results, imputed_results


def main():
    # 1. 加载数据
    original_file_path = 'C:/Users/24257/Desktop/21data.csv'  # 修改为实际的原始文件路径
    imputed_file_path = 'C:/Users/24257/Desktop/21data_imputed.csv'  # 修改为实际的补全后文件路径

    df_original, df_imputed = load_data(original_file_path, imputed_file_path)

    # 2. 定义特征列（根据实际数据调整）
    candidate_features = ['TEMP', 'DEWP', 'SLP', 'STP', 'VISIB', 'WDSP',
                          'MXSPD', 'GUST', 'MAX', 'MIN', 'PRCP']
    feature_columns = [col for col in candidate_features if col in df_original.columns and col in df_imputed.columns]

    print(f"\n分析使用的特征列：{feature_columns}")

    # 3. 数据质量对比
    missing_comparison = data_quality_comparison(df_original, df_imputed, feature_columns)

    # 4. 统计特征对比
    stats_original, stats_imputed, mean_diff, std_diff = statistical_feature_comparison(
        df_original, df_imputed, feature_columns
    )

    # 5. 时空特征对比
    monthly_diff, station_diff = spatiotemporal_comparison(
        df_original, df_imputed, feature_columns
    )

    # 6. 模型性能对比
    original_results, imputed_results = model_performance_comparison(
        df_original, df_imputed, feature_columns
    )

    print("\n补全前后数据分析完成！结果已保存为图表。")


if __name__ == "__main__":
    main()