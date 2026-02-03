import pandas as pd

# 读取文件
df1 = pd.read_csv(r'E:\美赛\数据清洗与探索\cleaned_data_long_format.csv')
df2 = pd.read_csv(r'E:\美赛\问题一（粉丝投票数）\fan_vote_predictions.csv')

# 清理列名
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()

# 直接合并，表1为主表
merged_df = pd.merge(df1, df2,
                     on=['celebrity_name', 'season', 'week'],
                     how='left')

# 如果两表有重复列名，上面的merge会自动添加后缀 '_x' 和 '_y'
# 检查并处理这些重复列
for col in df1.columns:
    if col + '_y' in merged_df.columns:
        # 用表2的数据填充表1中为空的值
        mask = merged_df[col + '_x'].isna() & merged_df[col + '_y'].notna()
        merged_df.loc[mask, col + '_x'] = merged_df.loc[mask, col + '_y']
        # 删除_y列
        merged_df = merged_df.drop(columns=[col + '_y'])
        # 重命名_x列为原列名
        merged_df = merged_df.rename(columns={col + '_x': col})

# 保存结果
merged_df.to_csv('表一_合并后.csv', index=False, encoding='utf-8-sig')
print("合并完成！")