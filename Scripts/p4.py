import pandas as pd
import numpy as np
import matplotlib

# 【关键修改1】设置非交互式后端，解决 PyCharm 中 tostring_rgb 报错问题
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. 数据加载与预处理
# ==========================================
def load_and_preprocess(file_path):
    # 读取数据
    df = pd.read_csv(file_path)

    # 确保数值类型，处理非数值错误
    df['total_judge_score'] = pd.to_numeric(df['total_judge_score'], errors='coerce')
    df['estimated_fan_votes'] = pd.to_numeric(df['estimated_fan_votes'], errors='coerce')

    # 移除缺失关键数据的行
    df = df.dropna(subset=['total_judge_score', 'estimated_fan_votes'])

    # 简单的周次排序，确保按赛季和周次处理
    df = df.sort_values(['season', 'week'])
    return df


# ==========================================
# 2. 模拟核心逻辑 (三层级系统)
# ==========================================
def simulate_season_results(df):
    results = []

    # 获取每一季的最后一周，作为决赛周标识
    max_weeks = df.groupby('season')['week'].max().to_dict()

    # 按赛季和周次分组进行模拟
    for (season, week), group in df.groupby(['season', 'week']):
        group = group.copy()

        # 计算当周总分，用于归一化 (Share)
        total_judge = group['total_judge_score'].sum()
        total_fan = group['estimated_fan_votes'].sum()

        if total_judge == 0 or total_fan == 0:
            continue

        # 计算份额 (Share)
        group['judge_share'] = group['total_judge_score'] / total_judge
        group['fan_share'] = group['estimated_fan_votes'] / total_fan

        # 初始化模拟列
        group['tier_applied'] = ''
        group['final_score'] = 0.0
        group['simulated_eliminated'] = 0

        # --- 层级 3: 决赛周 (Tier 3: Final Week) ---
        if week == max_weeks.get(season, -1):
            # 权重: 60% 评委 + 40% 粉丝
            group['final_score'] = 0.6 * group['judge_share'] + 0.4 * group['fan_share']
            group['tier_applied'] = 'Tier 3 (Finals)'

            # 决赛淘汰/排名逻辑 (最低分者视为最后一名/淘汰)
            group['sim_rank'] = group['final_score'].rank(ascending=False)
            group['simulated_eliminated'] = (group['sim_rank'] == group['sim_rank'].max()).astype(int)

        else:
            # --- 层级 1 & 2: 常规与接近周 ---
            # 基础分: 50% 评委 + 50% 粉丝
            group['base_score'] = 0.5 * group['judge_share'] + 0.5 * group['fan_share']

            # 排序寻找倒数两名
            sorted_g = group.sort_values('base_score', ascending=True)

            if len(sorted_g) >= 2:
                bottom_1 = sorted_g.iloc[0]  # 倒数第一 (分数最低)
                bottom_2 = sorted_g.iloc[1]  # 倒数第二

                gap = bottom_2['base_score'] - bottom_1['base_score']

                # --- 层级 2: 接近周 (Tier 2: Close Call) ---
                # 触发条件: 基础分差距 < 5%
                if gap < 0.05:
                    group['tier_applied'] = 'Tier 2 (Close)'
                    group['final_score'] = group['base_score']  # 分数本身不变

                    # 评委拯救规则 (Judges' Save):
                    # 比较倒数两名的评委原始总分 (total_judge_score)
                    # 评委分更低者被淘汰，高者被拯救

                    b1_idx = bottom_1.name
                    b2_idx = bottom_2.name

                    if bottom_1['total_judge_score'] < bottom_2['total_judge_score']:
                        elim_idx = b1_idx  # 倒数第一评委分也低，确实该淘汰
                    elif bottom_1['total_judge_score'] > bottom_2['total_judge_score']:
                        elim_idx = b2_idx  # 倒数第一评委分高，被拯救 -> 淘汰倒数第二
                    else:
                        elim_idx = b1_idx  # 评委分平局，按原结果淘汰倒数第一

                    # 标记淘汰
                    group.loc[elim_idx, 'simulated_eliminated'] = 1

                else:
                    # --- 层级 1: 常规周 (Tier 1: Regular) ---
                    group['tier_applied'] = 'Tier 1 (Regular)'
                    group['final_score'] = group['base_score']
                    # 直接淘汰基础分最低者
                    group['simulated_eliminated'] = (group['base_score'] == group['base_score'].min()).astype(int)
            else:
                # 仅剩一人或数据不足，不进行淘汰
                group['tier_applied'] = 'Tier 1 (Single)'
                group['final_score'] = group['base_score']
                group['simulated_eliminated'] = 0

        results.append(group)

    return pd.concat(results)


# ==========================================
# 3. 可视化评估图表
# ==========================================
def plot_evaluation_charts(sim_df):
    # 设置绘图风格
    sns.set(style="whitegrid")

    # 字体设置：优先使用 SimHei (黑体) 显示中文，如果没有则回退到 Arial
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    print("Generating Chart 1...")
    # -------------------------------------------------------
    # 图表 1: 规则触发频率分布 (Tier Distribution)
    # -------------------------------------------------------
    plt.figure(figsize=(10, 6))
    tier_counts = sim_df[['season', 'week', 'tier_applied']].drop_duplicates()['tier_applied'].value_counts()

    # 【关键修改2】添加 hue=tier_counts.index 和 legend=False 以修复 Seaborn 警告
    ax1 = sns.barplot(x=tier_counts.index, y=tier_counts.values, hue=tier_counts.index, legend=False, palette='viridis')

    plt.title('Distribution of Applied Scoring Tiers (Frequency)', fontsize=14)
    plt.ylabel('Number of Weeks')
    plt.xlabel('Tier System')
    for i, v in enumerate(tier_counts.values):
        ax1.text(i, v + 0.1, str(v), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('Chart1_Tier_Distribution.png')
    plt.close()  # 关闭图形释放内存

    print("Generating Chart 2...")
    # -------------------------------------------------------
    # 图表 2: 淘汰者质量对比 (Quality of Eliminated Contestants)
    # -------------------------------------------------------
    # 比较实际淘汰者和模拟淘汰者的平均评委分
    if 'is_eliminated_this_week' in sim_df.columns:
        # 注意：这里假设 is_eliminated_this_week 为 1 表示被淘汰
        # 如果原始数据里用的是 "TRUE"/"FALSE" 字符串，可能需要转换，这里默认数值
        actual_elim_score = sim_df[sim_df['is_eliminated_this_week'] == 1]['total_judge_score'].mean()
        sim_elim_score = sim_df[sim_df['simulated_eliminated'] == 1]['total_judge_score'].mean()

        # 防止数据为空导致的 NaN
        if pd.isna(actual_elim_score): actual_elim_score = 0
        if pd.isna(sim_elim_score): sim_elim_score = 0

        plt.figure(figsize=(8, 6))
        bars = plt.bar(['Actual System', 'New System (Simulated)'], [actual_elim_score, sim_elim_score],
                       color=['gray', 'teal'])
        plt.title('Average Judge Score of Eliminated Contestants\n(Lower is Better for Elimination Quality)',
                  fontsize=14)
        plt.ylabel('Average Total Judge Score')

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig('Chart2_Elimination_Quality.png')
        plt.close()

    print("Generating Chart 3...")
    # -------------------------------------------------------
    # 图表 3: Tier 2 (评委拯救) 的影响 (Impact of Tier 2)
    # -------------------------------------------------------
    tier2_weeks = sim_df[sim_df['tier_applied'] == 'Tier 2 (Close)']
    if not tier2_weeks.empty:
        # 找出评委拯救了原本倒数第一的情况
        # 条件：该周原本Base Score最低的人，但在模拟中没有被淘汰
        saved_mask = (tier2_weeks['base_score'] == tier2_weeks.groupby(['season', 'week'])['base_score'].transform(
            'min')) & (tier2_weeks['simulated_eliminated'] == 0)
        num_saves = saved_mask.sum()
        total_close_weeks = len(tier2_weeks[['season', 'week']].drop_duplicates())

        if total_close_weeks > 0:
            plt.figure(figsize=(7, 7))
            plt.pie([num_saves, total_close_weeks - num_saves],
                    labels=['Outcome Changed by Judges', 'Outcome Same as Votes'],
                    autopct='%1.1f%%', colors=['gold', 'lightgray'], startangle=140)
            plt.title(f'Impact of Tier 2 (Judges Save) on "Close Call" Weeks\n(Total Close Weeks: {total_close_weeks})',
                      fontsize=14)
            plt.tight_layout()
            plt.savefig('Chart3_Tier2_Impact.png')
            plt.close()

    print("Generating Chart 4...")
    # -------------------------------------------------------
    # 图表 4: 公平性相关性 (Fairness Correlation)
    # -------------------------------------------------------
    plt.figure(figsize=(10, 6))
    # hue 在这里使用是正常的
    sns.scatterplot(data=sim_df, x='judge_share', y='final_score', hue='tier_applied', alpha=0.7, palette='deep')
    plt.title('Correlation: Judge Share vs. New System Final Score', fontsize=14)
    plt.xlabel('Judge Share (Technical Merit)')
    plt.ylabel('New System Final Score')
    plt.plot([0, 0.25], [0, 0.25], 'r--', label='Perfect Correlation Line')  # 参考线
    plt.legend(title='Tier Applied')
    plt.tight_layout()
    plt.savefig('Chart4_Correlation.png')
    plt.close()

    print("Generating Chart 5...")

    # -------------------------------------------------------
    # 图表 5: 戏剧性/生存边际 (Survival Margins)
    # -------------------------------------------------------
    def calc_margin(g):
        if g['simulated_eliminated'].sum() == 0: return None
        elim_score = g.loc[g['simulated_eliminated'] == 1, 'final_score'].values[0]
        survivors = g.loc[g['simulated_eliminated'] == 0, 'final_score']
        if len(survivors) == 0: return None
        return (survivors - elim_score).min()

    margins = sim_df.groupby(['season', 'week']).apply(calc_margin).dropna()

    if not margins.empty:
        plt.figure(figsize=(10, 6))
        sns.histplot(margins, bins=20, kde=True, color='purple')
        plt.title('Distribution of Survival Margins (New System)\n(Closer to 0 = More Dramatic)', fontsize=14)
        plt.xlabel('Score Difference between Eliminated and Lowest Survivor')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig('Chart5_Drama_Margins.png')
        plt.close()

    print("Generating Chart 6...")
    # -------------------------------------------------------
    # 图表 6: 系统干预频率 (System Intervention Frequency)
    # -------------------------------------------------------
    # 对比：新系统淘汰者 vs 纯粹50/50最低分者
    intervention_data = []
    for (season, week), g in sim_df.groupby(['season', 'week']):
        # 纯50/50基准下的倒数第一
        lowest_base = g.sort_values('base_score').iloc[0]

        # 模拟系统下的淘汰者
        eliminated = g[g['simulated_eliminated'] == 1]

        if not eliminated.empty:
            elim_person = eliminated.iloc[0]
            if lowest_base['celebrity_name'] != elim_person['celebrity_name']:
                intervention_data.append({'season': season, 'type': 'Intervention'})
            else:
                intervention_data.append({'season': season, 'type': 'No Intervention'})

    int_df = pd.DataFrame(intervention_data)
    if not int_df.empty:
        plt.figure(figsize=(12, 6))
        sns.countplot(data=int_df, x='season', hue='type', palette='Set2')
        plt.title('Frequency of System Intervention per Season', fontsize=14)
        plt.ylabel('Number of Weeks')
        plt.legend(title='Result Type')
        plt.tight_layout()
        plt.savefig('Chart6_Intervention.png')
        plt.close()


# ==========================================
# 主程序执行
# ==========================================
if __name__ == "__main__":
    # 1. 加载
    file_path = '表一_合并后.csv'
    try:
        df = load_and_preprocess(file_path)
        print(f"Data loaded successfully. Rows: {len(df)}")

        # 2. 模拟
        simulated_results = simulate_season_results(df)
        print("Simulation complete.")

        # 3. 绘图
        plot_evaluation_charts(simulated_results)
        print("All charts generated and saved successfully.")

        # 可选：保存模拟结果数据
        simulated_results.to_csv('simulation_results.csv', index=False)

    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found. Please check the file name.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")