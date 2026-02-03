import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def plot_drama_comparison_v2(file_path):
    # ==========================================
    # 1. 数据准备
    # ==========================================
    df = pd.read_csv(file_path)
    df['total_judge_score'] = pd.to_numeric(df['total_judge_score'], errors='coerce')
    df['estimated_fan_votes'] = pd.to_numeric(df['estimated_fan_votes'], errors='coerce')
    df = df.dropna(subset=['total_judge_score', 'estimated_fan_votes'])

    max_weeks = df.groupby('season')['week'].max().to_dict()

    old_margins = []
    new_margins = []

    # ==========================================
    # 2. 模拟计算
    # ==========================================
    for (season, week), group in df.groupby(['season', 'week']):
        group = group.copy()

        total_judge = group['total_judge_score'].sum()
        total_fan = group['estimated_fan_votes'].sum()

        if total_judge == 0 or total_fan == 0:
            continue

        group['judge_share'] = group['total_judge_score'] / total_judge
        group['fan_share'] = group['estimated_fan_votes'] / total_fan

        # --- 旧赛制 (Old System) ---
        group['old_score'] = 0.5 * group['judge_share'] + 0.5 * group['fan_share']
        old_sorted = group.sort_values('old_score')
        if len(old_sorted) >= 2:
            margin = old_sorted.iloc[1]['old_score'] - old_sorted.iloc[0]['old_score']
            old_margins.append(margin)

        # --- 新赛制 (New System) ---
        if week == max_weeks.get(season, -1):
            group['new_score'] = 0.6 * group['judge_share'] + 0.4 * group['fan_share']
        else:
            group['new_score'] = 0.5 * group['judge_share'] + 0.5 * group['fan_share']

        new_sorted = group.sort_values('new_score')
        if len(new_sorted) >= 2:
            margin = new_sorted.iloc[1]['new_score'] - new_sorted.iloc[0]['new_score']
            new_margins.append(margin)

    # ==========================================
    # 3. 绘图 (高对比配色)
    # ==========================================
    plt.figure(figsize=(10, 6))

    # 使用鲜明的红蓝对比
    # 天蓝色 (Blue) 代表旧系统
    sns.kdeplot(old_margins, fill=True, color='#3498db', label='Old System (Standard 50/50)', alpha=0.4, linewidth=2)
    # 番茄红 (Red) 代表新系统，突出其戏剧性
    sns.kdeplot(new_margins, fill=True, color='#e74c3c', label='New System (3-Tier Model)', alpha=0.5, linewidth=2)

    plt.title('Comparison of "Drama Factor": Survival Margin Distribution\n(Red vs. Blue Comparison)', fontsize=14,
              fontweight='bold')
    plt.xlabel('Score Difference between Eliminated and Survivor', fontsize=12)
    plt.ylabel('Density (Frequency)', fontsize=12)
    plt.xlim(0, 0.15)

    # 添加注释
    plt.annotate('New System Peak\n(More "Nail-biting" Moments)',
                 xy=(0.01, 15), xytext=(0.04, 20),
                 arrowprops=dict(facecolor='#c0392b', shrink=0.05),
                 fontsize=11, color='#c0392b', fontweight='bold')

    plt.legend(fontsize=11, loc='upper right')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_filename = 'Chart_Drama_Comparison_Contrast.png'
    plt.savefig(output_filename)
    print(f"Chart generated: {output_filename}")


if __name__ == "__main__":
    plot_drama_comparison_v2('表一_合并后.csv')