import pandas as pd
import numpy as np
import matplotlib

# 设置后端，避免在无界面环境下报错
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def sensitivity_analysis(file_path):
    # ========================================================
    # 1. 数据加载与预处理
    # ========================================================
    df = pd.read_csv(file_path)
    df['total_judge_score'] = pd.to_numeric(df['total_judge_score'], errors='coerce')
    df['estimated_fan_votes'] = pd.to_numeric(df['estimated_fan_votes'], errors='coerce')
    df = df.dropna(subset=['total_judge_score', 'estimated_fan_votes'])

    # 识别决赛周
    max_weeks = df.groupby('season')['week'].max().to_dict()

    # ========================================================
    # 分析 1: 阈值敏感性 (Threshold Sensitivity) - Tier 2
    # 目标: 观察阈值从 0% 增加到 15% 时，Tier 2 的触发频率
    # ========================================================

    gaps = []

    for (season, week), group in df.groupby(['season', 'week']):
        # 跳过决赛周 (因为 Tier 2 只适用于常规周)
        if week == max_weeks.get(season, -1):
            continue

        total_judge = group['total_judge_score'].sum()
        total_fan = group['estimated_fan_votes'].sum()

        if total_judge == 0 or total_fan == 0:
            continue

        # 显式复制，避免 SettingWithCopyWarning
        group = group.copy()

        # 计算基础分 (50/50)
        group['judge_share'] = group['total_judge_score'] / total_judge
        group['fan_share'] = group['estimated_fan_votes'] / total_fan
        group['base_score'] = 0.5 * group['judge_share'] + 0.5 * group['fan_share']

        # 计算倒数两名的分差 Gap
        sorted_g = group.sort_values(by='base_score', ascending=True)  # 升序：第0个是最低分
        if len(sorted_g) >= 2:
            gap = sorted_g.iloc[1]['base_score'] - sorted_g.iloc[0]['base_score']
            gaps.append(gap)

    # 计算不同阈值下的触发率
    thresholds = np.linspace(0, 0.15, 61)  # 从 0.00 到 0.15
    trigger_rates = []
    total_weeks = len(gaps)

    for t in thresholds:
        # 统计 gap 小于阈值 t 的周数
        count = sum(1 for g in gaps if g < t)
        rate = (count / total_weeks) * 100 if total_weeks > 0 else 0
        trigger_rates.append(rate)

    # --- 绘图 1: 阈值敏感性 ---
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds * 100, trigger_rates, color='#2980b9', linewidth=2.5, marker='o', markersize=4)

    # 标记当前选择 (5%)
    plt.axvline(x=5, color='#e74c3c', linestyle='--', linewidth=2, label='Selected Threshold (5%)')

    # 标注黄金区间 (3% - 7%)
    plt.axvspan(3, 7, color='#f1c40f', alpha=0.2, label='Golden Balance Zone')

    plt.title('Sensitivity Analysis: Tier 2 Trigger Frequency vs. Threshold', fontsize=14, fontweight='bold')
    plt.xlabel('Threshold Epsilon (%)', fontsize=12)
    plt.ylabel('Trigger Frequency (% of Regular Weeks)', fontsize=12)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)

    # 添加当前值标签
    if len(trigger_rates) > 0:
        idx = (np.abs(thresholds - 0.05)).argmin()
        current_rate = trigger_rates[idx]
        plt.text(5.2, current_rate, f'Current Rate: {current_rate:.1f}%', color='#c0392b', fontweight='bold',
                 va='center')

    plt.tight_layout()
    plt.savefig('Chart_Sensitivity_Threshold.png')
    print("Generated Chart_Sensitivity_Threshold.png")

    # ========================================================
    # 分析 2: 权重敏感性 (Weight Sensitivity) - Tier 3 决赛
    # 目标: 观察评委权重从 0.4 到 0.8 变化时，冠军是否稳定
    # ========================================================

    # 准备决赛数据
    final_weeks_data = []
    for (season, week), group in df.groupby(['season', 'week']):
        if week == max_weeks.get(season, -1):
            total_judge = group['total_judge_score'].sum()
            total_fan = group['estimated_fan_votes'].sum()
            if total_judge == 0 or total_fan == 0: continue

            # 存储份额数据用于快速计算
            shares = pd.DataFrame({
                'celebrity_name': group['celebrity_name'].values,
                'judge_share': (group['total_judge_score'] / total_judge).values,
                'fan_share': (group['estimated_fan_votes'] / total_fan).values
            })
            final_weeks_data.append((season, shares))

    # 计算基准冠军 (Judge Weight = 0.6)
    baseline_winners = {}
    for season, df_final in final_weeks_data:
        score = 0.6 * df_final['judge_share'] + 0.4 * df_final['fan_share']
        # 冠军是得分最高者
        winner = df_final.loc[score.idxmax(), 'celebrity_name']
        baseline_winners[season] = winner

    # 计算不同权重下的冠军一致性
    weights = np.linspace(0.4, 0.8, 41)  # 0.40 到 0.80
    consistency_rates = []

    for w in weights:
        match_count = 0
        total_seasons = len(final_weeks_data)

        for season, df_final in final_weeks_data:
            # 计算新权重下的得分
            score = w * df_final['judge_share'] + (1 - w) * df_final['fan_share']
            winner = df_final.loc[score.idxmax(), 'celebrity_name']

            # 与基准冠军比较
            if winner == baseline_winners[season]:
                match_count += 1

        rate = (match_count / total_seasons) * 100 if total_seasons > 0 else 0
        consistency_rates.append(rate)

    # --- 绘图 2: 权重敏感性 ---
    plt.figure(figsize=(10, 6))
    plt.plot(weights, consistency_rates, color='#27ae60', linewidth=2.5, marker='s', markersize=4)

    # 标记当前选择 (0.6)
    plt.axvline(x=0.6, color='#e74c3c', linestyle='--', linewidth=2, label='Selected Weight (0.6)')

    # 标记高稳定性区域 (>90% 一致性)
    stable_weights = weights[np.array(consistency_rates) >= 90]
    if len(stable_weights) > 0:
        plt.axvspan(stable_weights.min(), stable_weights.max(), color='#2ecc71', alpha=0.2,
                    label='High Stability Zone (>90%)')

    plt.title('Sensitivity Analysis: Winner Consistency vs. Judge Weight (Finals)', fontsize=14, fontweight='bold')
    plt.xlabel('Judge Weight (w)', fontsize=12)
    plt.ylabel('Winner Consistency (% Matching Baseline)', fontsize=12)
    plt.ylim(0, 105)
    plt.legend(loc='lower left')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('Chart_Sensitivity_Weight.png')
    print("Generated Chart_Sensitivity_Weight.png")


if __name__ == "__main__":
    # 请确保文件名正确
    sensitivity_analysis('表一_合并后.csv')