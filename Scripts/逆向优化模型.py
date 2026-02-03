import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# 设置英文字体
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建结果文件夹
results_dir = Path("results1")
results_dir.mkdir(exist_ok=True)

# ============================ 1. 数据加载 ============================
print("Step 1: Loading cleaned data...")
long_df = pd.read_csv("results1/cleaned_data_long_format.csv")

# 筛选实际比赛周次
competition_data = long_df[
    (long_df['has_competed'] == 1) &
    (long_df['total_judge_score'].notna())
    ].copy()

print(f"Competition records: {len(competition_data)}")
print(f"Seasons: {competition_data['season'].unique()[:10]}...")

# ============================ 2. 粉丝投票估算模型 ============================
print("\nStep 2: Applying fan vote estimation model...")


class FanVoteEstimator:
    def __init__(self):
        self.results = {}

    def estimate_for_week(self, week_data, voting_rule):
        """估算单周的粉丝投票"""
        n_contestants = len(week_data)

        # 重置索引以便使用位置索引
        week_data_reset = week_data.reset_index(drop=True)
        judge_scores = week_data_reset['total_judge_score'].values

        # 查找淘汰者
        eliminated_mask = week_data_reset['is_eliminated_this_week'] == 1
        eliminated_indices = np.where(eliminated_mask)[0]

        if len(eliminated_indices) == 0:
            # 本周无人淘汰
            return self._estimate_no_elimination(judge_scores, voting_rule)

        eliminated_idx = eliminated_indices[0]

        if voting_rule == 'rank_based':
            return self._rank_based_estimation(judge_scores, eliminated_idx, n_contestants)
        else:  # percent_based
            return self._percent_based_estimation(judge_scores, eliminated_idx, n_contestants)

    def _rank_based_estimation(self, judge_scores, eliminated_idx, n):
        """排名法下的粉丝投票估算"""
        # 初始化粉丝投票
        fan_votes = np.ones(n) * 1000

        # 确保淘汰者的粉丝排名尽可能差
        fan_votes[eliminated_idx] = 1

        # 其他人根据评委分数给予不同投票
        for i in range(n):
            if i != eliminated_idx:
                fan_votes[i] = 1000 + judge_scores[i] * 100

        # 验证约束是否满足
        if self._check_rank_constraint(judge_scores, fan_votes, eliminated_idx):
            return fan_votes
        else:
            return self._adjust_for_rank_constraint(judge_scores, eliminated_idx, n)

    def _check_rank_constraint(self, judge_scores, fan_votes, eliminated_idx):
        """检查排名约束是否满足"""
        judge_ranks = np.argsort(np.argsort(-judge_scores)) + 1
        fan_ranks = np.argsort(np.argsort(-fan_votes)) + 1
        total_ranks = judge_ranks + fan_ranks
        return total_ranks[eliminated_idx] == np.max(total_ranks)

    def _adjust_for_rank_constraint(self, judge_scores, eliminated_idx, n):
        """调整粉丝投票以满足排名约束"""
        fan_votes = np.ones(n) * 1000
        fan_votes[eliminated_idx] = 1

        non_eliminated = [i for i in range(n) if i != eliminated_idx]

        if non_eliminated:
            min_judge_idx = np.argmin(judge_scores[non_eliminated])
            min_judge_idx_original = non_eliminated[min_judge_idx]

            fan_votes[min_judge_idx_original] = 2000

            for i in non_eliminated:
                if i != min_judge_idx_original:
                    fan_votes[i] = 800 + judge_scores[i] * 50

        return fan_votes

    def _percent_based_estimation(self, judge_scores, eliminated_idx, n):
        """百分比法下的粉丝投票估算"""
        fan_votes = np.ones(n) * 10000
        fan_votes[eliminated_idx] = 1000

        for i in range(n):
            if i != eliminated_idx:
                fan_votes[i] = 10000 + judge_scores[i] * 1000

        if self._check_percent_constraint(judge_scores, fan_votes, eliminated_idx):
            return fan_votes
        else:
            return self._adjust_for_percent_constraint(judge_scores, eliminated_idx, n)

    def _check_percent_constraint(self, judge_scores, fan_votes, eliminated_idx):
        """检查百分比约束是否满足"""
        total_judge = np.sum(judge_scores)
        total_fan = np.sum(fan_votes)
        judge_percents = judge_scores / total_judge
        fan_percents = fan_votes / total_fan
        total_percents = judge_percents + fan_percents
        return total_percents[eliminated_idx] == np.min(total_percents)

    def _adjust_for_percent_constraint(self, judge_scores, eliminated_idx, n):
        """调整以满足百分比约束"""
        fan_votes = np.ones(n) * 10000
        fan_votes[eliminated_idx] = 500

        non_eliminated = [i for i in range(n) if i != eliminated_idx]
        judge_percents = judge_scores / np.sum(judge_scores)

        if non_eliminated:
            max_judge_idx = np.argmax(judge_percents[non_eliminated])
            max_judge_idx_original = non_eliminated[max_judge_idx]

            fan_votes[max_judge_idx_original] = 15000

            for i in non_eliminated:
                if i != max_judge_idx_original:
                    fan_votes[i] = 8000 + judge_scores[i] * 800

        return fan_votes

    def _estimate_no_elimination(self, judge_scores, voting_rule):
        """无人淘汰周的估算"""
        n = len(judge_scores)
        base = 10000 if voting_rule == 'percent_based' else 1000
        return base + judge_scores * (base / 10)


# 应用模型
estimator = FanVoteEstimator()
all_predictions = []

grouped = competition_data.groupby(['season', 'week'])

for (season, week), group in grouped:
    if len(group) < 2:
        continue

    try:
        group_reset = group.reset_index(drop=True)
        voting_rule = group_reset['voting_rule'].iloc[0]
        fan_votes = estimator.estimate_for_week(group_reset, voting_rule)

        if fan_votes is not None:
            for idx in range(len(group_reset)):
                all_predictions.append({
                    'season': season,
                    'week': week,
                    'celebrity_name': group_reset.loc[idx, 'celebrity_name'],
                    'total_judge_score': group_reset.loc[idx, 'total_judge_score'],
                    'estimated_fan_votes': fan_votes[idx],
                    'voting_rule': voting_rule,
                    'is_eliminated_this_week': group_reset.loc[idx, 'is_eliminated_this_week']
                })

    except Exception as e:
        print(f"Error processing season {season}, week {week}: {e}")

predictions_df = pd.DataFrame(all_predictions)
print(f"Predictions generated for {len(predictions_df)} records")

# ============================ 3. 一致性检验 ============================
print("\nStep 3: Consistency validation...")


def validate_predictions(predictions_df):
    """验证估算结果的一致性"""
    validation_results = []

    for (season, week), week_predictions in predictions_df.groupby(['season', 'week']):
        n_contestants = len(week_predictions)

        # 获取实际淘汰者
        actual_eliminated = week_predictions[
            week_predictions['is_eliminated_this_week'] == 1
            ]['celebrity_name'].tolist()

        if not actual_eliminated:
            validation_results.append({
                'season': season,
                'week': week,
                'n_contestants': n_contestants,
                'actual_eliminated': 'None',
                'predicted_eliminated': 'None',
                'match': True,
                'match_type': 'no_elimination'
            })
            continue

        actual_eliminated = actual_eliminated[0]

        # 根据规则预测淘汰者
        voting_rule = week_predictions['voting_rule'].iloc[0]
        judge_scores = week_predictions['total_judge_score'].values
        fan_votes = week_predictions['estimated_fan_votes'].values

        if voting_rule == 'rank_based':
            judge_ranks = np.argsort(np.argsort(-judge_scores)) + 1
            fan_ranks = np.argsort(np.argsort(-fan_votes)) + 1
            total_ranks = judge_ranks + fan_ranks
            predicted_idx = np.argmax(total_ranks)
        else:
            judge_total = np.sum(judge_scores)
            fan_total = np.sum(fan_votes)
            judge_percents = judge_scores / judge_total
            fan_percents = fan_votes / fan_total
            total_percents = judge_percents + fan_percents
            predicted_idx = np.argmin(total_percents)

        predicted_eliminated = week_predictions.iloc[predicted_idx]['celebrity_name']
        match = predicted_eliminated == actual_eliminated

        validation_results.append({
            'season': season,
            'week': week,
            'n_contestants': n_contestants,
            'actual_eliminated': actual_eliminated,
            'predicted_eliminated': predicted_eliminated,
            'match': match,
            'match_type': 'correct' if match else 'incorrect'
        })

    return pd.DataFrame(validation_results)


validation_df = validate_predictions(predictions_df)

# 计算一致性指标
total_weeks = len(validation_df)
weeks_with_elimination = validation_df[validation_df['actual_eliminated'] != 'None']
elimination_weeks = len(weeks_with_elimination)

if elimination_weeks > 0:
    correct_predictions = weeks_with_elimination['match'].sum()
    match_rate = correct_predictions / elimination_weeks * 100
else:
    match_rate = 0

print(f"\nConsistency Metrics:")
print(f"Total weeks analyzed: {total_weeks}")
print(f"Weeks with elimination: {elimination_weeks}")
print(f"Correct elimination predictions: {correct_predictions}")
print(f"Match rate: {match_rate:.2f}%")

# ============================ 4. 基础确定性分析 ============================
print("\nStep 4: Basic certainty analysis...")


def analyze_basic_certainty(predictions_df):
    """基础确定性分析"""
    certainty_metrics = []

    for (season, week), week_data in predictions_df.groupby(['season', 'week']):
        n = len(week_data)

        # 检查是否有淘汰
        has_elimination = week_data['is_eliminated_this_week'].sum() > 0

        if not has_elimination or n < 2:
            certainty_metrics.append({
                'season': season,
                'week': week,
                'n_contestants': n,
                'has_elimination': has_elimination,
                'elimination_margin': 0,
                'fan_vote_cv': 0.5,
                'judge_fan_correlation': 0,
                'certainty_score': 0.5
            })
            continue

        judge_scores = week_data['total_judge_score'].values
        fan_votes = week_data['estimated_fan_votes'].values
        voting_rule = week_data['voting_rule'].iloc[0]

        # 计算确定性指标
        if voting_rule == 'rank_based':
            judge_ranks = np.argsort(np.argsort(-judge_scores)) + 1
            fan_ranks = np.argsort(np.argsort(-fan_votes)) + 1
            total_ranks = judge_ranks + fan_ranks
            eliminated_idx = week_data['is_eliminated_this_week'].values.argmax()
            eliminated_rank = total_ranks[eliminated_idx]
            other_ranks = [total_ranks[i] for i in range(n) if i != eliminated_idx]
            margin = eliminated_rank - max(other_ranks) if other_ranks else 0
        else:
            judge_total = np.sum(judge_scores)
            fan_total = np.sum(fan_votes)
            judge_percents = judge_scores / judge_total
            fan_percents = fan_votes / fan_total
            total_percents = judge_percents + fan_percents
            eliminated_idx = week_data['is_eliminated_this_week'].values.argmax()
            eliminated_percent = total_percents[eliminated_idx]
            other_percents = [total_percents[i] for i in range(n) if i != eliminated_idx]
            margin = min(other_percents) - eliminated_percent if other_percents else 0

        # 粉丝投票变异系数
        cv = np.std(fan_votes) / np.mean(fan_votes) if np.mean(fan_votes) > 0 else 0

        # 评委-粉丝相关性
        if n > 1 and np.std(judge_scores) > 0 and np.std(fan_votes) > 0:
            correlation = np.corrcoef(judge_scores, fan_votes)[0, 1]
        else:
            correlation = 0

        # 综合确定性评分
        margin_score = min(1.0, abs(margin) / 10)
        cv_score = 1 / (1 + cv)
        corr_score = (1 + correlation) / 2
        certainty = (margin_score * 0.4 + cv_score * 0.3 + corr_score * 0.3)

        certainty_metrics.append({
            'season': season,
            'week': week,
            'n_contestants': n,
            'has_elimination': has_elimination,
            'elimination_margin': margin,
            'fan_vote_cv': cv,
            'judge_fan_correlation': correlation,
            'certainty_score': certainty
        })

    return pd.DataFrame(certainty_metrics)


certainty_df = analyze_basic_certainty(predictions_df)

print(f"\nBasic Certainty Analysis Summary:")
print(f"Average certainty score: {certainty_df['certainty_score'].mean():.3f}")
print(f"Average elimination margin: {certainty_df[certainty_df['has_elimination']]['elimination_margin'].mean():.3f}")
print(f"Average fan vote CV: {certainty_df['fan_vote_cv'].mean():.3f}")
print(f"Average judge-fan correlation: {certainty_df['judge_fan_correlation'].mean():.3f}")

# ============================ 5. 详细确定性分析 ============================
print("\nStep 5: Detailed certainty analysis...")


def analyze_contestant_certainty(predictions_df, certainty_df):
    """分析不同选手的确定性差异"""
    contestant_certainty = []

    for name, contestant_data in predictions_df.groupby('celebrity_name'):
        weeks = contestant_data[['season', 'week']].drop_duplicates()
        certainties = []

        for _, row in weeks.iterrows():
            season, week = row['season'], row['week']
            certainty = certainty_df[
                (certainty_df['season'] == season) &
                (certainty_df['week'] == week)
                ]['certainty_score'].values

            if len(certainty) > 0:
                certainties.append(certainty[0])

        if certainties:
            contestant_certainty.append({
                'celebrity_name': name,
                'n_weeks': len(certainties),
                'avg_certainty': np.mean(certainties),
                'std_certainty': np.std(certainties),
                'min_certainty': np.min(certainties),
                'max_certainty': np.max(certainties),
                'certainty_range': np.max(certainties) - np.min(certainties)
            })

    return pd.DataFrame(contestant_certainty)


def analyze_weekly_certainty_pattern(certainty_df):
    """分析周次确定性模式"""
    weekly_patterns = []

    for week, week_data in certainty_df.groupby('week'):
        weekly_patterns.append({
            'week': week,
            'avg_certainty': week_data['certainty_score'].mean(),
            'std_certainty': week_data['certainty_score'].std(),
            'n_weeks': len(week_data),
            'avg_contestants': week_data['n_contestants'].mean(),
            'elimination_rate': week_data['has_elimination'].mean()
        })

    return pd.DataFrame(weekly_patterns)


def analyze_rule_certainty_difference(predictions_df, certainty_df):
    """分析规则间的确定性差异"""
    merged_data = predictions_df.merge(
        certainty_df[['season', 'week', 'certainty_score']],
        on=['season', 'week']
    )

    rule_stats = merged_data.groupby('voting_rule').agg({
        'certainty_score': ['mean', 'std', 'count'],
        'estimated_fan_votes': ['mean', 'std'],
        'total_judge_score': ['mean', 'std']
    }).round(3)

    return rule_stats


# 执行详细分析
contestant_certainty_df = analyze_contestant_certainty(predictions_df, certainty_df)
weekly_patterns_df = analyze_weekly_certainty_pattern(certainty_df)
rule_certainty_stats = analyze_rule_certainty_difference(predictions_df, certainty_df)

print("\nContestant Certainty Analysis:")
print(f"Most certain contestants (top 5):")
top_contestants = contestant_certainty_df.nlargest(5, 'avg_certainty')
for _, row in top_contestants.iterrows():
    print(f"  {row['celebrity_name']}: {row['avg_certainty']:.3f} (range: {row['certainty_range']:.3f})")

print(f"\nLeast certain contestants (bottom 5):")
bottom_contestants = contestant_certainty_df.nsmallest(5, 'avg_certainty')
for _, row in bottom_contestants.iterrows():
    print(f"  {row['celebrity_name']}: {row['avg_certainty']:.3f} (range: {row['certainty_range']:.3f})")

print(f"\nWeekly Certainty Pattern:")
print(f"Highest certainty week: {weekly_patterns_df.loc[weekly_patterns_df['avg_certainty'].idxmax()]['week']} "
      f"({weekly_patterns_df['avg_certainty'].max():.3f})")
print(f"Lowest certainty week: {weekly_patterns_df.loc[weekly_patterns_df['avg_certainty'].idxmin()]['week']} "
      f"({weekly_patterns_df['avg_certainty'].min():.3f})")

print(f"\nRule-based Certainty Comparison:")
print(rule_certainty_stats)

# ============================ 6. 不确定性来源分解 ============================
print("\nStep 6: Uncertainty source decomposition...")


def analyze_uncertainty_sources(predictions_df, certainty_df):
    """分解不确定性的来源"""
    uncertainty_sources = []

    for (season, week), week_data in predictions_df.groupby(['season', 'week']):
        n = len(week_data)

        # 获取确定性数据
        week_certainty = certainty_df[
            (certainty_df['season'] == season) &
            (certainty_df['week'] == week)
            ]

        if len(week_certainty) == 0:
            continue

        judge_scores = week_data['total_judge_score'].values
        fan_votes = week_data['estimated_fan_votes'].values
        certainty_score = week_certainty['certainty_score'].iloc[0]

        # 计算各来源贡献度
        # 1. 评委分数离散度
        judge_cv = np.std(judge_scores) / np.mean(judge_scores) if np.mean(judge_scores) > 0 else 0
        judge_contribution = judge_cv / (1 + judge_cv)

        # 2. 粉丝投票离散度
        fan_cv = np.std(fan_votes) / np.mean(fan_votes) if np.mean(fan_votes) > 0 else 0
        fan_contribution = fan_cv / (1 + fan_cv)

        # 3. 淘汰明确性
        margin = week_certainty['elimination_margin'].iloc[0] if 'elimination_margin' in week_certainty.columns else 0
        margin_contribution = 1 / (1 + abs(margin))

        # 4. 规则复杂度
        voting_rule = week_data['voting_rule'].iloc[0]
        rule_factor = 0.6 if voting_rule == 'percent_based' else 0.4

        # 归一化贡献度
        total_contribution = judge_contribution + fan_contribution + margin_contribution + rule_factor
        if total_contribution > 0:
            judge_pct = judge_contribution / total_contribution
            fan_pct = fan_contribution / total_contribution
            margin_pct = margin_contribution / total_contribution
            rule_pct = rule_factor / total_contribution
        else:
            judge_pct = fan_pct = margin_pct = rule_pct = 0.25

        uncertainty_sources.append({
            'season': season,
            'week': week,
            'n_contestants': n,
            'certainty_score': certainty_score,
            'judge_variation_contribution': judge_pct,
            'fan_variation_contribution': fan_pct,
            'elimination_margin_contribution': margin_pct,
            'rule_complexity_contribution': rule_pct,
            'primary_source': max(['judge', 'fan', 'margin', 'rule'],
                                  key=lambda x: [judge_pct, fan_pct, margin_pct, rule_pct][
                                      ['judge', 'fan', 'margin', 'rule'].index(x)])
        })

    return pd.DataFrame(uncertainty_sources)


uncertainty_sources_df = analyze_uncertainty_sources(predictions_df, certainty_df)

print("\nUncertainty Source Analysis:")
print(f"Average contributions:")
print(f"  Judge score variation: {uncertainty_sources_df['judge_variation_contribution'].mean() * 100:.1f}%")
print(f"  Fan vote variation: {uncertainty_sources_df['fan_variation_contribution'].mean() * 100:.1f}%")
print(f"  Elimination margin: {uncertainty_sources_df['elimination_margin_contribution'].mean() * 100:.1f}%")
print(f"  Rule complexity: {uncertainty_sources_df['rule_complexity_contribution'].mean() * 100:.1f}%")

primary_source_counts = uncertainty_sources_df['primary_source'].value_counts()
print(f"\nPrimary uncertainty source distribution:")
for source, count in primary_source_counts.items():
    percentage = count / len(uncertainty_sources_df) * 100
    print(f"  {source}: {count} weeks ({percentage:.1f}%)")

# ============================ 7. 保存所有结果 ============================
print("\nStep 7: Saving all results...")

# 保存主要结果
predictions_df.to_csv('results1/fan_vote_predictions.csv', index=False)
validation_df.to_csv('results1/consistency_validation.csv', index=False)
certainty_df.to_csv('results1/certainty_analysis.csv', index=False)

# 保存详细分析结果
contestant_certainty_df.to_csv('results1/contestant_certainty_analysis.csv', index=False)
weekly_patterns_df.to_csv('results1/weekly_certainty_patterns.csv', index=False)
uncertainty_sources_df.to_csv('results1/uncertainty_sources_analysis.csv', index=False)
rule_certainty_stats.to_csv('results1/rule_certainty_comparison.csv')

print("All results saved to results1/ folder")

# ============================ 8. 可视化 ============================
print("\nStep 8: Creating comprehensive visualizations...")

# 图表1: 一致性分布
plt.figure(figsize=(10, 6))
match_counts = validation_df[validation_df['actual_eliminated'] != 'None']['match'].value_counts()
if len(match_counts) == 2:
    plt.bar(['Correct', 'Incorrect'], match_counts.values, color=['green', 'red'], alpha=0.7)
    plt.title(f'Prediction Accuracy: {match_rate:.1f}%', fontsize=14, fontweight='bold')
elif len(match_counts) == 1:
    if True in match_counts.index:
        plt.bar(['Correct'], match_counts[True], color='green', alpha=0.7)
    else:
        plt.bar(['Incorrect'], match_counts[False], color='red', alpha=0.7)
plt.xlabel('Prediction Outcome', fontsize=12)
plt.ylabel('Number of Weeks', fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('results1/prediction_accuracy.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表2: 选手确定性分布
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(contestant_certainty_df['avg_certainty'], bins=20, edgecolor='black', alpha=0.7)
plt.title('Distribution of Contestant Certainty', fontsize=14, fontweight='bold')
plt.xlabel('Average Certainty Score', fontsize=12)
plt.ylabel('Number of Contestants', fontsize=12)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(contestant_certainty_df['n_weeks'], contestant_certainty_df['avg_certainty'], alpha=0.5)
plt.title('Certainty vs Weeks Competed', fontsize=14, fontweight='bold')
plt.xlabel('Number of Weeks Competed', fontsize=12)
plt.ylabel('Average Certainty Score', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results1/contestant_certainty_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表3: 周次确定性趋势
plt.figure(figsize=(10, 6))
plt.plot(weekly_patterns_df['week'], weekly_patterns_df['avg_certainty'], marker='o', linewidth=2)
plt.fill_between(weekly_patterns_df['week'],
                 weekly_patterns_df['avg_certainty'] - weekly_patterns_df['std_certainty'],
                 weekly_patterns_df['avg_certainty'] + weekly_patterns_df['std_certainty'],
                 alpha=0.3)
plt.title('Certainty Trend Across Weeks', fontsize=14, fontweight='bold')
plt.xlabel('Week', fontsize=12)
plt.ylabel('Certainty Score', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(range(1, int(max(weekly_patterns_df['week'])) + 1))
plt.savefig('results1/weekly_certainty_trend.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表4: 不确定性来源分解
plt.figure(figsize=(10, 6))
sources = ['Judge Variation', 'Fan Variation', 'Elimination Margin', 'Rule Complexity']
contributions = [
    uncertainty_sources_df['judge_variation_contribution'].mean() * 100,
    uncertainty_sources_df['fan_variation_contribution'].mean() * 100,
    uncertainty_sources_df['elimination_margin_contribution'].mean() * 100,
    uncertainty_sources_df['rule_complexity_contribution'].mean() * 100
]
colors = ['lightblue', 'lightgreen', 'lightcoral', 'gold']
bars = plt.bar(sources, contributions, color=colors, alpha=0.7)
plt.title('Uncertainty Source Contributions', fontsize=14, fontweight='bold')
plt.xlabel('Uncertainty Source', fontsize=12)
plt.ylabel('Contribution Percentage (%)', fontsize=12)
plt.ylim(0, 40)
plt.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bar, value in zip(bars, contributions):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
             f'{value:.1f}%', ha='center', va='bottom', fontsize=11)

plt.savefig('results1/uncertainty_sources_decomposition.png', dpi=300, bbox_inches='tight')
plt.show()

# 图表5: 两种规则的确定性对比
plt.figure(figsize=(8, 6))
rule_data = predictions_df.merge(certainty_df[['season', 'week', 'certainty_score']],
                                 on=['season', 'week'])
rule_groups = rule_data.groupby('voting_rule')['certainty_score']

rule_labels = ['Rank-based', 'Percent-based']
rule_means = [rule_groups.get_group('rank_based').mean() if 'rank_based' in rule_groups.groups else 0,
              rule_groups.get_group('percent_based').mean() if 'percent_based' in rule_groups.groups else 0]

plt.bar(rule_labels, rule_means, color=['skyblue', 'lightcoral'], alpha=0.7)
plt.title('Average Certainty by Voting Rule', fontsize=14, fontweight='bold')
plt.xlabel('Voting Rule', fontsize=12)
plt.ylabel('Certainty Score', fontsize=12)
plt.ylim(0, 0.6)
plt.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for i, v in enumerate(rule_means):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=12)

plt.savefig('results1/certainty_by_rule.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 50)
print("COMPREHENSIVE ANALYSIS COMPLETED")
print("=" * 50)
print("SUMMARY:")
print(f"1. Model Performance:")
print(f"   - Match rate: {match_rate:.2f}% ({correct_predictions}/{elimination_weeks} weeks)")
print(f"   - Total predictions: {len(predictions_df)} records")
print(f"2. Certainty Analysis:")
print(f"   - Average certainty: {certainty_df['certainty_score'].mean():.3f}")
print(f"   - Contestant range: {contestant_certainty_df['avg_certainty'].min():.3f} to "
      f"{contestant_certainty_df['avg_certainty'].max():.3f}")
print(f"   - Weekly trend: Week {weekly_patterns_df.loc[weekly_patterns_df['avg_certainty'].idxmax()]['week']} "
      f"has highest certainty")
print(f"3. Rule Comparison:")
print(f"   - Rank-based: {rule_means[0]:.3f}")
print(f"   - Percent-based: {rule_means[1]:.3f}")
print(f"4. Uncertainty Sources:")
print(f"   - Primary source: {primary_source_counts.index[0]} "
      f"({primary_source_counts.iloc[0] / len(uncertainty_sources_df) * 100:.1f}% of weeks)")
print(f"5. Files Generated:")
print(f"   - 8 CSV files with detailed analysis")
print(f"   - 5 visualization figures")
print("=" * 50)