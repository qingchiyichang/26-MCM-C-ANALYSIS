import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# 设置英文字体
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# 创建结果文件夹
results_dir = Path("results1")
results_dir.mkdir(exist_ok=True)

# 1. 读取数据
print("Step 1: Loading data...")
df = pd.read_csv("2026_MCM_Problem_C_Data.csv")

# 显示数据基本信息
print(f"Data shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Seasons in data: {df['season'].unique()[:10]}...")

# 2. 基本数据清洗
print("\nStep 2: Basic data cleaning...")

# 检查并处理缺失值
print(f"Missing values in key columns:")
print(df[['celebrity_name', 'season', 'results', 'placement']].isnull().sum())

# 处理选手信息中的缺失值
df['celebrity_homestate'] = df['celebrity_homestate'].fillna('Unknown')
df['celebrity_homecountry/region'] = df['celebrity_homecountry/region'].fillna('Unknown')

# 3. 解析淘汰信息 - 修正函数
print("\nStep 3: Parsing elimination information...")


def parse_elimination_week(result_str):
    """从results列解析淘汰周次"""
    if pd.isna(result_str):
        return None
    result_str = str(result_str)

    # 转换为小写以便匹配
    result_lower = result_str.lower()

    if 'eliminated week' in result_lower:
        try:
            # 提取周次数字
            week_str = result_lower.split('eliminated week')[1].strip()
            # 提取数字部分
            week_num = ''.join(filter(str.isdigit, week_str))
            return int(week_num) if week_num else None
        except:
            return None
    elif 'withdrew' in result_lower:
        return 'withdrew'
    elif any(x in result_lower for x in ['1st place', '2nd place', '3rd place', '4th place', '5th place']):
        return 'finalist'
    return None


# 添加淘汰周次列到原始数据框
df['elimination_week'] = df['results'].apply(parse_elimination_week)

# 4. 将宽表转换为长表（Tidy Data）
print("\nStep 4: Transforming wide format to long format...")

# 识别所有评委分数列
judge_score_cols = [col for col in df.columns if 'judge' in col and 'score' in col]

# 创建周次到列名的映射
week_patterns = {}
for col in judge_score_cols:
    # 提取周次和评委编号
    parts = col.split('_')
    if len(parts) >= 2:
        week_part = parts[0]  # week1, week2, etc.
        judge_part = parts[1]  # judge1, judge2, etc.

        # 提取周次数字
        try:
            week_num = int(week_part.replace('week', ''))
            if week_num not in week_patterns:
                week_patterns[week_num] = {}
            week_patterns[week_num][judge_part] = col
        except:
            continue

# 创建长格式数据
long_data = []

for idx, row in df.iterrows():
    celebrity_name = row['celebrity_name']
    season = row['season']
    elimination_info = row['elimination_week']

    for week_num in sorted(week_patterns.keys()):
        # 获取本周所有评委分数
        judge_scores = []
        valid_scores = []

        for judge in ['judge1', 'judge2', 'judge3', 'judge4']:
            if judge in week_patterns[week_num]:
                col_name = week_patterns[week_num][judge]
                score = row[col_name]

                # 处理N/A和0值
                if pd.isna(score) or str(score).upper() == 'N/A':
                    score_val = np.nan
                else:
                    try:
                        score_val = float(score)
                    except:
                        score_val = np.nan

                judge_scores.append(score_val)
                if not np.isnan(score_val) and score_val > 0:
                    valid_scores.append(score_val)
            else:
                judge_scores.append(np.nan)

        # 计算本周评委总分（忽略N/A）
        total_score = np.nan
        if valid_scores:
            total_score = sum(valid_scores)

        # 判断是否被淘汰
        is_eliminated = 0
        is_finalist = 0
        withdrew = 0

        if elimination_info == 'finalist':
            is_finalist = 1
        elif elimination_info == 'withdrew':
            # 需要更精确地确定退赛周次
            # 这里简化处理：如果本周没有有效分数，视为已退赛
            if not valid_scores:
                withdrew = 1
        elif isinstance(elimination_info, (int, float)):
            if week_num >= elimination_info:
                is_eliminated = 1

        # 确定该周是否实际比赛（有有效分数）
        has_competed = 1 if len(valid_scores) > 0 else 0

        # 添加到长格式数据
        long_data.append({
            'celebrity_name': celebrity_name,
            'ballroom_partner': row['ballroom_partner'],
            'celebrity_industry': row['celebrity_industry'],
            'celebrity_homestate': row['celebrity_homestate'],
            'celebrity_homecountry/region': row['celebrity_homecountry/region'],
            'celebrity_age_during_season': row['celebrity_age_during_season'],
            'season': season,
            'results': row['results'],
            'placement': row['placement'],
            'elimination_week': elimination_info,  # 添加这一列
            'week': week_num,
            'judge1_score': judge_scores[0] if len(judge_scores) > 0 else np.nan,
            'judge2_score': judge_scores[1] if len(judge_scores) > 1 else np.nan,
            'judge3_score': judge_scores[2] if len(judge_scores) > 2 else np.nan,
            'judge4_score': judge_scores[3] if len(judge_scores) > 3 else np.nan,
            'total_judge_score': total_score,
            'is_eliminated_this_week': is_eliminated,
            'is_finalist': is_finalist,
            'withdrew': withdrew,
            'has_competed': has_competed
        })

# 创建长格式DataFrame
long_df = pd.DataFrame(long_data)

# 5. 添加投票规则标识
print("\nStep 5: Adding voting rule identifier...")


def get_voting_rule(season):
    """根据赛季确定投票规则"""
    if season in [1, 2] or (season >= 28 and season <= 34):
        return 'rank_based'  # 排名法
    elif season >= 3 and season <= 27:
        return 'percent_based'  # 百分比法
    else:
        return 'unknown'


long_df['voting_rule'] = long_df['season'].apply(get_voting_rule)

# 6. 处理特殊事件
print("\nStep 6: Handling special events...")

# 标记退赛选手
long_df['is_withdrew'] = long_df['withdrew']

# 标记实际比赛周次（有有效分数）
long_df['competed_this_week'] = long_df['has_competed']

# 7. 保存清洗后的数据
print("\nStep 7: Saving cleaned data...")

# 保存长格式数据
long_df.to_csv(results_dir / 'cleaned_data_long_format.csv', index=False)

# 创建汇总统计
summary_stats = {
    'total_celebrities': df['celebrity_name'].nunique(),
    'total_seasons': df['season'].nunique(),
    'total_weeks': long_df['week'].nunique(),
    'total_records_long_format': len(long_df),
    'seasons_rank_based': len(long_df[long_df['voting_rule'] == 'rank_based']['season'].unique()),
    'seasons_percent_based': len(long_df[long_df['voting_rule'] == 'percent_based']['season'].unique()),
    'total_eliminations': long_df['is_eliminated_this_week'].sum(),
    'total_finalists': long_df['is_finalist'].sum(),
    'total_withdrew': long_df['is_withdrew'].sum()
}

# 保存汇总统计
summary_df = pd.DataFrame([summary_stats])
summary_df.to_csv(results_dir / 'data_summary.csv', index=False)

print("\nData cleaning completed!")
print(f"Original data shape: {df.shape}")
print(f"Long format data shape: {long_df.shape}")
print(f"Results saved to: {results_dir}/")

# 8. 创建关键数据探索图表
print("\nStep 8: Creating exploratory data visualizations...")

# 图表1: 评委分数分布
plt.figure(figsize=(12, 8))

# 提取所有评委分数（不包括NaN和0）
all_scores = []
for judge_col in ['judge1_score', 'judge2_score', 'judge3_score', 'judge4_score']:
    scores = long_df[judge_col].dropna()
    scores = scores[scores > 0]  # 排除淘汰后的0分
    all_scores.extend(scores.tolist())

plt.subplot(2, 2, 1)
plt.hist(all_scores, bins=30, edgecolor='black', alpha=0.7)
plt.title('Distribution of Judge Scores', fontsize=14, fontweight='bold')
plt.xlabel('Score', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(True, alpha=0.3)

# 图表2: 各赛季选手数量
plt.subplot(2, 2, 2)
season_counts = df.groupby('season')['celebrity_name'].nunique().sort_index()
plt.bar(season_counts.index, season_counts.values, alpha=0.7)
plt.title('Number of Celebrities per Season', fontsize=14, fontweight='bold')
plt.xlabel('Season', fontsize=12)
plt.ylabel('Number of Celebrities', fontsize=12)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')

# 图表3: 选手年龄分布
plt.subplot(2, 2, 3)
age_data = df['celebrity_age_during_season'].dropna()
plt.hist(age_data, bins=20, edgecolor='black', alpha=0.7, color='green')
plt.title('Age Distribution of Celebrities', fontsize=14, fontweight='bold')
plt.xlabel('Age', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.grid(True, alpha=0.3)

# 图表4: 行业分布
plt.subplot(2, 2, 4)
industry_counts = df['celebrity_industry'].value_counts().head(10)
plt.barh(range(len(industry_counts)), industry_counts.values, alpha=0.7)
plt.title('Top 10 Celebrity Industries', fontsize=14, fontweight='bold')
plt.xlabel('Count', fontsize=12)
plt.yticks(range(len(industry_counts)), industry_counts.index)
plt.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(results_dir / 'exploratory_analysis_1.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表5: 各周平均评委分数趋势
plt.figure(figsize=(12, 6))

# 计算各周平均总分（只包括实际比赛周次）
weekly_avg = long_df[long_df['total_judge_score'].notna()].groupby('week')['total_judge_score'].mean()

plt.subplot(1, 2, 1)
plt.plot(weekly_avg.index, weekly_avg.values, marker='o', linewidth=2, markersize=4)
plt.title('Average Judge Score by Week', fontsize=14, fontweight='bold')
plt.xlabel('Week', fontsize=12)
plt.ylabel('Average Total Score', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(range(1, max(weekly_avg.index) + 1))

# 图表6: 投票规则分布
plt.subplot(1, 2, 2)
rule_counts = long_df['voting_rule'].value_counts()
colors = ['skyblue', 'lightcoral', 'lightgray']
plt.pie(rule_counts.values, labels=rule_counts.index, autopct='%1.1f%%',
        colors=colors, startangle=90, textprops={'fontsize': 11})
plt.title('Distribution of Voting Rules', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(results_dir / 'exploratory_analysis_2.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表7: 淘汰周次分布 - 修正版本
plt.figure(figsize=(10, 6))

# 从原始数据框提取淘汰周次数据
elimination_weeks = []
for week in df['elimination_week'].dropna():
    if isinstance(week, (int, float)):
        elimination_weeks.append(week)

if elimination_weeks:  # 确保列表不为空
    plt.hist(elimination_weeks, bins=range(1, 15), edgecolor='black', alpha=0.7,
             color='orange', align='left', rwidth=0.8)
    plt.title('Distribution of Elimination Weeks', fontsize=14, fontweight='bold')
    plt.xlabel('Week of Elimination', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    max_week = int(max(elimination_weeks)) if elimination_weeks else 10
    plt.xticks(range(1, max_week + 2))
    plt.grid(True, alpha=0.3, axis='y')
else:
    print("Warning: No elimination week data found for visualization")

plt.tight_layout()
plt.savefig(results_dir / 'elimination_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表8: 评委数量分析
plt.figure(figsize=(10, 6))


# 计算每周有有效分数的评委数量
def count_valid_judges(row):
    count = 0
    for judge in ['judge1_score', 'judge2_score', 'judge3_score', 'judge4_score']:
        if not pd.isna(row[judge]) and row[judge] > 0:
            count += 1
    return count


long_df['judge_count'] = long_df.apply(count_valid_judges, axis=1)
judge_count_by_week = long_df[long_df['judge_count'] > 0].groupby('week')['judge_count'].mean()

plt.bar(judge_count_by_week.index, judge_count_by_week.values, alpha=0.7, color='purple')
plt.title('Average Number of Judges per Week', fontsize=14, fontweight='bold')
plt.xlabel('Week', fontsize=12)
plt.ylabel('Average Number of Judges', fontsize=12)
plt.xticks(range(1, int(max(judge_count_by_week.index)) + 1))
plt.ylim(0, 4.5)
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(results_dir / 'judge_count_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nVisualizations saved to {results_dir}/")
print("Files created:")
for file in results_dir.glob("*"):
    print(f"  - {file.name}")

# 显示数据样本
print("\nSample of cleaned long format data:")
print(long_df[['celebrity_name', 'season', 'week', 'total_judge_score',
               'is_eliminated_this_week', 'voting_rule']].head(10))

print("\nData summary:")
for key, value in summary_stats.items():
    print(f"{key}: {value}")

# 额外分析：显示每个赛季的周数分布
print("\nWeekly distribution across seasons:")
weekly_dist = long_df.groupby('season')['week'].max()
print(weekly_dist.describe())