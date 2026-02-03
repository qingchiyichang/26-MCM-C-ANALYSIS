"""
DWTS投票系统分析脚本 - 任务二
作者：MCM 2026 Problem C Team
日期：2026-01-30
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import sys
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置设置 ====================
# 设置中文字体问题（使用英文字体）
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# 创建输出目录
output_dir = Path("results2")
output_dir.mkdir(exist_ok=True)

# 设置日志输出
log_file = open("analysis_log.txt", "w", encoding="utf-8")
original_stdout = sys.stdout

class Tee:
    """同时输出到控制台和文件的类"""
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()

sys.stdout = Tee(original_stdout, log_file)

# ==================== 辅助函数 ====================
def log_message(message):
    """记录带时间戳的消息"""
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# JSON序列化辅助函数
def convert_to_serializable(obj):
    """将numpy/pandas类型转换为Python原生类型"""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Series):
        return obj.tolist()
    elif isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient='records')
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    elif pd.isna(obj):
        return None
    else:
        return obj

# ==================== 数据加载与预处理 ====================
log_message("Step 1: Loading and preprocessing data...")

# 加载数据
try:
    data_file = "表一_合并后.csv"
    long_df = pd.read_csv(data_file, encoding='utf-8')
    log_message(f"Successfully loaded data from {data_file}")
    log_message(f"Data shape: {long_df.shape}")
    log_message(f"Columns: {list(long_df.columns)}")
except FileNotFoundError:
    log_message(f"Error: File {data_file} not found in current directory")
    sys.exit(1)
except Exception as e:
    log_message(f"Error loading data: {str(e)}")
    sys.exit(1)

# 数据验证
required_columns = ['celebrity_name', 'season', 'week', 'total_judge_score',
                    'estimated_fan_votes', 'is_eliminated_this_week', 'placement']
missing_cols = [col for col in required_columns if col not in long_df.columns]
if missing_cols:
    log_message(f"Warning: Missing required columns: {missing_cols}")

# 添加投票规则标识
def get_voting_rule(season):
    """Determine voting rule based on season"""
    if season in [1, 2] or (season >= 28 and season <= 34):
        return 'rank_based'
    elif season >= 3 and season <= 27:
        return 'percent_based'
    else:
        return 'unknown'

long_df['voting_rule'] = long_df['season'].apply(get_voting_rule)

# 处理粉丝投票数据（将空值转为0）
long_df['estimated_fan_votes'] = pd.to_numeric(long_df['estimated_fan_votes'], errors='coerce')
long_df['estimated_fan_votes'] = long_df['estimated_fan_votes'].fillna(0)

log_message(f"Voting rule distribution:")
log_message(str(long_df['voting_rule'].value_counts()))

# ==================== 投票方法计算函数 ====================
def calculate_rank_based_score(week_df):
    """Calculate combined score using rank-based method"""
    result_df = week_df.copy()

    # 计算评委分排名（1=最高分）
    result_df['judge_rank'] = result_df['total_judge_score'].rank(ascending=False, method='min')

    # 计算粉丝投票排名（1=最高票数）
    result_df['fan_rank'] = result_df['estimated_fan_votes'].rank(ascending=False, method='min')

    # 综合排名 = 评委排名 + 粉丝排名（越低越好）
    result_df['combined_rank'] = result_df['judge_rank'] + result_df['fan_rank']

    # 确定淘汰者（综合排名最高者）
    max_rank = result_df['combined_rank'].max()
    result_df['eliminated_by_rank'] = (result_df['combined_rank'] == max_rank).astype(int)

    return result_df

def calculate_percent_based_score(week_df):
    """Calculate combined score using percent-based method"""
    result_df = week_df.copy()

    # 计算评委百分比
    total_judge_score = result_df['total_judge_score'].sum()
    if total_judge_score > 0:
        result_df['judge_percent'] = result_df['total_judge_score'] / total_judge_score * 100
    else:
        result_df['judge_percent'] = 0

    # 计算粉丝投票百分比
    total_fan_votes = result_df['estimated_fan_votes'].sum()
    if total_fan_votes > 0:
        result_df['fan_percent'] = result_df['estimated_fan_votes'] / total_fan_votes * 100
    else:
        result_df['fan_percent'] = 0

    # 综合百分比 = 评委百分比 + 粉丝百分比（越高越好）
    result_df['combined_percent'] = result_df['judge_percent'] + result_df['fan_percent']

    # 确定淘汰者（综合百分比最低者）
    min_percent = result_df['combined_percent'].min()
    result_df['eliminated_by_percent'] = (result_df['combined_percent'] == min_percent).astype(int)

    return result_df

# ==================== 任务1：比较两种投票方法 ====================
log_message("\n" + "="*80)
log_message("TASK 1: Comparing Two Voting Methods Across Seasons")
log_message("="*80)

def compare_voting_methods_all_seasons(df):
    """Compare the two voting methods across all seasons"""
    results = []

    # Group by season and week
    grouped = df.groupby(['season', 'week'])
    total_groups = len(grouped)
    log_message(f"Processing {total_groups} season-week combinations...")

    for idx, ((season, week), week_df) in enumerate(grouped, 1):
        if idx % 100 == 0:
            log_message(f"  Processed {idx}/{total_groups} week-groups...")

        # Filter only competing contestants
        week_df_competing = week_df[week_df['has_competed'] == 1].copy()
        if len(week_df_competing) < 2:  # Need at least 2 contestants
            continue

        # Apply both methods
        rank_result = calculate_rank_based_score(week_df_competing)
        percent_result = calculate_percent_based_score(week_df_competing)

        # Find eliminated contestants
        rank_eliminated = rank_result[rank_result['eliminated_by_rank'] == 1]['celebrity_name'].values
        percent_eliminated = percent_result[percent_result['eliminated_by_percent'] == 1]['celebrity_name'].values

        # Get actual eliminated contestant
        actual_eliminated = week_df[week_df['is_eliminated_this_week'] == 1]['celebrity_name'].values
        actual_elim = actual_eliminated[0] if len(actual_eliminated) > 0 else None

        # Record results
        results.append({
            'season': int(season) if not pd.isna(season) else season,
            'week': int(week) if not pd.isna(week) else week,
            'n_contestants': int(len(week_df_competing)),
            'rank_eliminated': rank_eliminated[0] if len(rank_eliminated) > 0 else None,
            'percent_eliminated': percent_eliminated[0] if len(percent_eliminated) > 0 else None,
            'actual_eliminated': actual_elim,
            'methods_agree': rank_eliminated[0] == percent_eliminated[0] if len(rank_eliminated) > 0 and len(percent_eliminated) > 0 else None,
            'voting_rule': week_df['voting_rule'].iloc[0] if len(week_df) > 0 else None
        })

    results_df = pd.DataFrame(results)
    return results_df

# Execute comparison
comparison_results = compare_voting_methods_all_seasons(long_df)

# Analyze results
total_weeks = len(comparison_results)
agreement_weeks = comparison_results['methods_agree'].sum()
agreement_rate = float(agreement_weeks / total_weeks * 100) if total_weeks > 0 else 0

log_message(f"\nComparison Results Summary:")
log_message(f"Total weeks analyzed: {total_weeks}")
log_message(f"Weeks with method agreement: {agreement_weeks}")
log_message(f"Agreement rate: {agreement_rate:.2f}%")

# Analyze which method is more fan-friendly
disagreements = comparison_results[~comparison_results['methods_agree']]
rank_fan_friendly = 0
percent_fan_friendly = 0

if len(disagreements) > 0:
    fan_friendly_analysis = []

    for _, row in disagreements.iterrows():
        # Get fan votes for eliminated contestants
        rank_fan_votes = long_df[(long_df['celebrity_name'] == row['rank_eliminated']) &
                               (long_df['season'] == row['season']) &
                               (long_df['week'] == row['week'])]['estimated_fan_votes']

        percent_fan_votes = long_df[(long_df['celebrity_name'] == row['percent_eliminated']) &
                                  (long_df['season'] == row['season']) &
                                  (long_df['week'] == row['week'])]['estimated_fan_votes']

        if len(rank_fan_votes) > 0 and len(percent_fan_votes) > 0:
            rank_votes = rank_fan_votes.iloc[0]
            percent_votes = percent_fan_votes.iloc[0]

            # Determine which method eliminated contestant with higher fan votes
            if percent_votes > rank_votes:
                fan_friendly_analysis.append('percent')
            else:
                fan_friendly_analysis.append('rank')

    if fan_friendly_analysis:
        rank_fan_friendly = float(fan_friendly_analysis.count('rank') / len(fan_friendly_analysis) * 100)
        percent_fan_friendly = float(fan_friendly_analysis.count('percent') / len(fan_friendly_analysis) * 100)

        log_message(f"\nFan-friendliness Analysis (based on {len(fan_friendly_analysis)} disagreement cases):")
        log_message(f"Rank method favors fan favorites: {rank_fan_friendly:.2f}% of cases")
        log_message(f"Percent method favors fan favorites: {percent_fan_friendly:.2f}% of cases")

# Visualization 1: Method Agreement by Season
plt.figure(figsize=(14, 6))
agreement_by_season = comparison_results.groupby('season')['methods_agree'].mean() * 100

plt.subplot(1, 2, 1)
plt.bar(agreement_by_season.index, agreement_by_season.values, alpha=0.7)
plt.axhline(y=agreement_rate, color='red', linestyle='--', label=f'Overall: {agreement_rate:.1f}%')
plt.title('Method Agreement Rate by Season', fontsize=14, fontweight='bold')
plt.xlabel('Season', fontsize=12)
plt.ylabel('Agreement Rate (%)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# Visualization 2: Fan Influence Comparison
plt.subplot(1, 2, 2)
# Calculate fan influence metrics
fan_influence_data = []
for season in long_df['season'].unique():
    season_data = long_df[long_df['season'] == season]
    valid_data = season_data[season_data['estimated_fan_votes'] > 0]

    if len(valid_data) > 10:
        # Calculate correlation between judge scores and fan votes
        corr = valid_data['total_judge_score'].corr(valid_data['estimated_fan_votes'])

        # Calculate fan vote volatility
        fan_volatility = valid_data['estimated_fan_votes'].std() / valid_data['estimated_fan_votes'].mean() if valid_data['estimated_fan_votes'].mean() > 0 else 0

        fan_influence_data.append({
            'season': int(season),
            'correlation': float(corr) if not pd.isna(corr) else 0,
            'fan_volatility': float(fan_volatility) if not pd.isna(fan_volatility) else 0,
            'voting_rule': valid_data['voting_rule'].iloc[0] if len(valid_data) > 0 else 'unknown'
        })

fan_influence_df = pd.DataFrame(fan_influence_data)

# Plot correlation by voting rule
colors = {'rank_based': 'blue', 'percent_based': 'red', 'unknown': 'gray'}
for rule in fan_influence_df['voting_rule'].unique():
    rule_data = fan_influence_df[fan_influence_df['voting_rule'] == rule]
    plt.scatter(rule_data['season'], rule_data['correlation'],
                color=colors.get(rule, 'black'), label=rule.replace('_', ' ').title(),
                s=50, alpha=0.7)

plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
plt.title('Judge-Fan Correlation by Voting Rule', fontsize=14, fontweight='bold')
plt.xlabel('Season', fontsize=12)
plt.ylabel('Correlation Coefficient', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'method_comparison_analysis.png', dpi=300, bbox_inches='tight')
plt.close()

log_message(f"\nTask 1 visualization saved to: {output_dir / 'method_comparison_analysis.png'}")

# ==================== 任务2：争议案例分析 ====================
log_message("\n" + "="*80)
log_message("TASK 2: Analyzing Controversial Cases")
log_message("="*80)

def analyze_controversial_player(player_name, season, df):
    """Analyze a specific controversial player"""
    # Get player data
    player_data = df[(df['celebrity_name'] == player_name) &
                    (df['season'] == season)].copy()

    if len(player_data) == 0:
        log_message(f"  Warning: No data found for {player_name} in season {season}")
        return None

    # Get all season data
    season_data = df[df['season'] == season]

    weekly_analysis = []

    for week in sorted(player_data['week'].unique()):
        week_data = season_data[season_data['week'] == week]
        week_data_competing = week_data[week_data['has_competed'] == 1]

        if len(week_data_competing) < 2:
            continue

        # Apply both methods
        rank_result = calculate_rank_based_score(week_data_competing)
        percent_result = calculate_percent_based_score(week_data_competing)

        # Get player's results
        player_rank = rank_result[rank_result['celebrity_name'] == player_name]
        player_percent = percent_result[percent_result['celebrity_name'] == player_name]

        if len(player_rank) == 0 or len(player_percent) == 0:
            continue

        # Determine if player would be eliminated
        would_be_eliminated_rank = bool(player_rank['eliminated_by_rank'].iloc[0] == 1)
        would_be_eliminated_percent = bool(player_percent['eliminated_by_percent'].iloc[0] == 1)

        # Check actual elimination
        actual_eliminated = bool(player_data[player_data['week'] == week]['is_eliminated_this_week'].iloc[0] == 1)

        weekly_analysis.append({
            'week': int(week),
            'judge_score': float(player_data[player_data['week'] == week]['total_judge_score'].iloc[0])
                          if not pd.isna(player_data[player_data['week'] == week]['total_judge_score'].iloc[0]) else 0.0,
            'fan_votes': float(player_data[player_data['week'] == week]['estimated_fan_votes'].iloc[0]),
            'judge_rank': float(player_rank['judge_rank'].iloc[0]) if not pd.isna(player_rank['judge_rank'].iloc[0]) else None,
            'fan_rank': float(player_rank['fan_rank'].iloc[0]) if not pd.isna(player_rank['fan_rank'].iloc[0]) else None,
            'combined_rank': float(player_rank['combined_rank'].iloc[0]) if not pd.isna(player_rank['combined_rank'].iloc[0]) else None,
            'judge_percent': float(player_percent['judge_percent'].iloc[0]) if not pd.isna(player_percent['judge_percent'].iloc[0]) else None,
            'fan_percent': float(player_percent['fan_percent'].iloc[0]) if not pd.isna(player_percent['fan_percent'].iloc[0]) else None,
            'combined_percent': float(player_percent['combined_percent'].iloc[0]) if not pd.isna(player_percent['combined_percent'].iloc[0]) else None,
            'would_be_eliminated_rank': would_be_eliminated_rank,
            'would_be_eliminated_percent': would_be_eliminated_percent,
            'actual_eliminated': actual_eliminated
        })

    if not weekly_analysis:
        return None

    analysis_df = pd.DataFrame(weekly_analysis)

    # Create visualization
    plt.figure(figsize=(12, 10))

    # Plot 1: Scores and Votes Trend
    plt.subplot(3, 2, 1)
    weeks = analysis_df['week']
    judge_scores = analysis_df['judge_score']
    fan_votes = analysis_df['fan_votes'] / 1000  # Scale for better visualization

    plt.plot(weeks, judge_scores, 'b-o', linewidth=2, markersize=6, label='Judge Score')
    plt.plot(weeks, fan_votes, 'r-s', linewidth=2, markersize=6, label='Fan Votes (/1000)')
    plt.title(f'{player_name}\nSeason {season}: Scores vs Votes', fontsize=12, fontweight='bold')
    plt.xlabel('Week', fontsize=11)
    plt.ylabel('Score / Votes', fontsize=11)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Rank Method Analysis
    plt.subplot(3, 2, 3)
    plt.plot(weeks, analysis_df['judge_rank'], 'b--o', label='Judge Rank', alpha=0.7)
    plt.plot(weeks, analysis_df['fan_rank'], 'r--s', label='Fan Rank', alpha=0.7)
    plt.plot(weeks, analysis_df['combined_rank'], 'g-^', linewidth=2, markersize=8, label='Combined Rank')

    # Mark elimination risk weeks
    danger_weeks = analysis_df[analysis_df['would_be_eliminated_rank']]['week']
    for week in danger_weeks:
        plt.axvline(x=week, color='red', linestyle=':', alpha=0.7, linewidth=2)

    plt.title('Rank Method Analysis', fontsize=12, fontweight='bold')
    plt.xlabel('Week', fontsize=11)
    plt.ylabel('Rank (Lower = Better)', fontsize=11)
    plt.gca().invert_yaxis()
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 3: Percent Method Analysis
    plt.subplot(3, 2, 4)
    plt.plot(weeks, analysis_df['judge_percent'], 'b--o', label='Judge %', alpha=0.7)
    plt.plot(weeks, analysis_df['fan_percent'], 'r--s', label='Fan %', alpha=0.7)
    plt.plot(weeks, analysis_df['combined_percent'], 'g-^', linewidth=2, markersize=8, label='Combined %')

    # Mark elimination risk weeks
    danger_weeks_percent = analysis_df[analysis_df['would_be_eliminated_percent']]['week']
    for week in danger_weeks_percent:
        plt.axvline(x=week, color='orange', linestyle=':', alpha=0.7, linewidth=2)

    plt.title('Percent Method Analysis', fontsize=12, fontweight='bold')
    plt.xlabel('Week', fontsize=11)
    plt.ylabel('Percentage (%)', fontsize=11)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 4: Survival Analysis
    plt.subplot(3, 2, (5, 6))

    # Calculate weeks survived under different methods
    max_week = season_data['week'].max()

    rank_elim_week = analysis_df[analysis_df['would_be_eliminated_rank']]['week'].min() if analysis_df['would_be_eliminated_rank'].any() else max_week + 1
    percent_elim_week = analysis_df[analysis_df['would_be_eliminated_percent']]['week'].min() if analysis_df['would_be_eliminated_percent'].any() else max_week + 1
    actual_elim_week = analysis_df[analysis_df['actual_eliminated']]['week'].min() if analysis_df['actual_eliminated'].any() else max_week + 1

    weeks_survived = {
        'Rank Method': int(min(rank_elim_week - 1, max_week)),
        'Percent Method': int(min(percent_elim_week - 1, max_week)),
        'Actual': int(min(actual_elim_week - 1, max_week))
    }

    colors = ['blue', 'red', 'green']
    bars = plt.bar(weeks_survived.keys(), weeks_survived.values(), color=colors, alpha=0.7)

    plt.title('Weeks Survived Under Different Voting Methods', fontsize=12, fontweight='bold')
    plt.ylabel('Weeks Survived', fontsize=11)
    plt.ylim(0, max(weeks_survived.values()) * 1.2)

    # Add value labels
    for bar, value in zip(bars, weeks_survived.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                f'{value}', ha='center', va='bottom', fontweight='bold')

    plt.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    filename = player_name.replace(" ", "_").replace("/", "_").replace("\\", "_")
    plt.savefig(output_dir / f'{filename}_controversy_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Calculate summary statistics
    summary = {
        'player': player_name,
        'season': int(season),
        'final_placement': int(player_data['placement'].iloc[0]) if not pd.isna(player_data['placement'].iloc[0]) else None,
        'weeks_with_lowest_judge': int(len(analysis_df[analysis_df['judge_rank'] == analysis_df['judge_rank'].max()])),
        'rank_elimination_risk': float(analysis_df['would_be_eliminated_rank'].sum() / len(analysis_df) * 100),
        'percent_elimination_risk': float(analysis_df['would_be_eliminated_percent'].sum() / len(analysis_df) * 100),
        'rank_elimination_week': int(rank_elim_week) if rank_elim_week <= max_week else 'Never',
        'percent_elimination_week': int(percent_elim_week) if percent_elim_week <= max_week else 'Never',
        'actual_elimination_week': int(actual_elim_week) if actual_elim_week <= max_week else 'Never',
        'preferred_method': 'Rank' if analysis_df['would_be_eliminated_rank'].sum() < analysis_df['would_be_eliminated_percent'].sum() else 'Percent'
    }

    return summary, analysis_df

# Define controversial cases
controversial_cases = [
    ('Jerry Rice', 2),
    ('Billy Ray Cyrus', 4),
    ('Bristol Palin', 11),
    ('Bobby Bones', 27)
]

controversy_results = {}
controversy_summaries = []

log_message("\nAnalyzing controversial cases:")
for player_name, season in controversial_cases:
    log_message(f"\n  Analyzing {player_name} (Season {season}):")
    result = analyze_controversial_player(player_name, season, long_df)

    if result:
        summary, analysis_df = result
        controversy_results[player_name] = analysis_df
        controversy_summaries.append(summary)

        log_message(f"    Final Placement: {summary['final_placement']}")
        log_message(f"    Weeks with lowest judge score: {summary['weeks_with_lowest_judge']}")
        log_message(f"    Rank method elimination risk: {summary['rank_elimination_risk']:.1f}%")
        log_message(f"    Percent method elimination risk: {summary['percent_elimination_risk']:.1f}%")
        log_message(f"    Preferred method for fairness: {summary['preferred_method']}")
        log_message(f"    Visualization saved to: {output_dir}/{player_name.replace(' ', '_')}_controversy_analysis.png")
    else:
        log_message(f"    No valid data found for analysis")

# Create combined visualization for all controversial cases
if controversy_summaries:
    plt.figure(figsize=(12, 8))

    # Prepare data
    players = [s['player'] for s in controversy_summaries]
    rank_risks = [s['rank_elimination_risk'] for s in controversy_summaries]
    percent_risks = [s['percent_elimination_risk'] for s in controversy_summaries]

    x = np.arange(len(players))
    width = 0.35

    plt.bar(x - width/2, rank_risks, width, label='Rank Method Risk', color='blue', alpha=0.7)
    plt.bar(x + width/2, percent_risks, width, label='Percent Method Risk', color='red', alpha=0.7)

    plt.xlabel('Contestant', fontsize=12)
    plt.ylabel('Elimination Risk (%)', fontsize=12)
    plt.title('Elimination Risk for Controversial Cases\nUnder Different Voting Methods',
              fontsize=14, fontweight='bold')
    plt.xticks(x, players, rotation=15)
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for i, (rank, percent) in enumerate(zip(rank_risks, percent_risks)):
        plt.text(i - width/2, rank + 1, f'{rank:.1f}%', ha='center', va='bottom', fontsize=9)
        plt.text(i + width/2, percent + 1, f'{percent:.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'all_controversial_cases_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    log_message(f"\nCombined visualization saved to: {output_dir / 'all_controversial_cases_comparison.png'}")

# ==================== 评委选择机制分析 ====================
log_message("\n" + "="*80)
log_message("TASK 3: Judges' Choice from Bottom Two Analysis")
log_message("="*80)

def simulate_judge_choice_elimination(df):
    """Simulate judges choosing which of bottom two to eliminate"""
    simulation_results = []

    # Filter for weeks with actual competition
    valid_weeks = df[df['has_competed'] == 1]
    grouped = valid_weeks.groupby(['season', 'week'])

    log_message(f"Simulating judges' choice for {len(grouped)} week-groups...")

    for idx, ((season, week), week_df) in enumerate(grouped, 1):
        if len(week_df) < 3:  # Need at least 3 contestants
            continue

        # Step 1: Find bottom two using rank method
        rank_result = calculate_rank_based_score(week_df)
        bottom_two = rank_result.nlargest(2, 'combined_rank')['celebrity_name'].tolist()

        # Step 2: Judges choose based on judge scores (lower = more likely to eliminate)
        bottom_data = week_df[week_df['celebrity_name'].isin(bottom_two)]

        if len(bottom_data) == 2:
            # Judge chooses contestant with lower judge score
            judge_choice = bottom_data.loc[bottom_data['total_judge_score'].idxmin(), 'celebrity_name']

            # Compare with rank method result
            rank_eliminated = rank_result[rank_result['eliminated_by_rank'] == 1]['celebrity_name'].iloc[0]

            # Get voting rule for this week
            voting_rule = week_df['voting_rule'].iloc[0]

            simulation_results.append({
                'season': int(season),
                'week': int(week),
                'bottom_two': str(bottom_two),
                'judge_choice': judge_choice,
                'rank_eliminated': rank_eliminated,
                'choice_differs': bool(judge_choice != rank_eliminated),
                'voting_rule': voting_rule,
                'judge_score_diff': float(abs(bottom_data['total_judge_score'].iloc[0] - bottom_data['total_judge_score'].iloc[1]))
            })

    simulation_df = pd.DataFrame(simulation_results)
    return simulation_df

# Run simulation
judge_choice_results = simulate_judge_choice_elimination(long_df)

if len(judge_choice_results) > 0:
    # Analyze results
    total_cases = len(judge_choice_results)
    different_choices = judge_choice_results['choice_differs'].sum()
    change_rate = float(different_choices / total_cases * 100) if total_cases > 0 else 0

    log_message(f"\nJudges' Choice Simulation Results:")
    log_message(f"Total simulated weeks: {total_cases}")
    log_message(f"Weeks with different outcome: {different_choices}")
    log_message(f"Change rate: {change_rate:.2f}%")

    # Analyze by voting rule
    log_message(f"\nBreakdown by Voting Rule:")
    for rule in judge_choice_results['voting_rule'].unique():
        rule_data = judge_choice_results[judge_choice_results['voting_rule'] == rule]
        rule_total = len(rule_data)
        rule_diff = rule_data['choice_differs'].sum()
        rule_rate = float(rule_diff / rule_total * 100) if rule_total > 0 else 0

        log_message(f"  {rule.replace('_', ' ').title()}: {rule_total} weeks, {rule_rate:.1f}% different")

    # Visualization
    plt.figure(figsize=(12, 5))

    # Plot 1: Impact by voting rule
    plt.subplot(1, 2, 1)
    impact_by_rule = judge_choice_results.groupby('voting_rule')['choice_differs'].mean() * 100

    colors = ['blue' if x == max(impact_by_rule.values) else 'gray' for x in impact_by_rule.values]
    bars = plt.bar(impact_by_rule.index, impact_by_rule.values, color=colors, alpha=0.7)

    plt.title("Impact of Judges' Choice\nby Voting Rule", fontsize=12, fontweight='bold')
    plt.xlabel('Voting Rule', fontsize=11)
    plt.ylabel('Percentage of Changed Outcomes (%)', fontsize=11)
    plt.ylim(0, max(impact_by_rule.values) * 1.2)

    # Add value labels
    for bar, value in zip(bars, impact_by_rule.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{value:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.grid(True, alpha=0.3, axis='y')

    # Plot 2: Distribution of judge score differences
    plt.subplot(1, 2, 2)

    # Categorize by whether choice differed
    same_choice = judge_choice_results[~judge_choice_results['choice_differs']]['judge_score_diff']
    diff_choice = judge_choice_results[judge_choice_results['choice_differs']]['judge_score_diff']

    if len(same_choice) > 0 and len(diff_choice) > 0:
        plt.hist(same_choice, bins=20, alpha=0.5, label='Same Outcome', color='green')
        plt.hist(diff_choice, bins=20, alpha=0.5, label='Different Outcome', color='red')

        plt.title("Judge Score Difference in Bottom Two", fontsize=12, fontweight='bold')
        plt.xlabel('Absolute Judge Score Difference', fontsize=11)
        plt.ylabel('Frequency', fontsize=11)
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / 'judge_choice_impact_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

    log_message(f"\nVisualization saved to: {output_dir / 'judge_choice_impact_analysis.png'}")
else:
    log_message("No valid data for judges' choice simulation")

# ==================== 生成最终推荐 ====================
log_message("\n" + "="*80)
log_message("FINAL RECOMMENDATIONS")
log_message("="*80)

# 统计争议案例中偏好哪种方法
rank_preferred = sum(1 for s in controversy_summaries if s['preferred_method'] == 'Rank') if controversy_summaries else 0
percent_preferred = sum(1 for s in controversy_summaries if s['preferred_method'] == 'Percent') if controversy_summaries else 0

# Compile all analysis results
final_recommendations = {
    'method_comparison': {
        'total_weeks_analyzed': int(total_weeks),
        'agreement_rate': agreement_rate,
        'rank_method_fan_friendly': rank_fan_friendly,
        'percent_method_fan_friendly': percent_fan_friendly
    },
    'controversy_cases': controversy_summaries,
    'judge_choice_impact': {
        'total_simulated_weeks': int(len(judge_choice_results)) if 'judge_choice_results' in locals() else 0,
        'change_rate': change_rate if 'change_rate' in locals() else 0
    },
    'final_recommendations': {}
}

# Generate recommendations based on analysis
recommendations = []

# 1. Based on method comparison
if agreement_rate > 80:
    recommendations.append("Both methods produce similar results in most cases (>80% agreement)")
elif agreement_rate > 60:
    recommendations.append("Methods show moderate agreement (60-80%), choice matters")
else:
    recommendations.append("Methods show significant differences (<60% agreement), careful selection needed")

# 2. Based on fan-friendliness
if rank_fan_friendly > percent_fan_friendly:
    recommendations.append(f"Rank method is more fan-friendly ({rank_fan_friendly:.1f}% vs {percent_fan_friendly:.1f}%)")
else:
    recommendations.append(f"Percent method is more fan-friendly ({percent_fan_friendly:.1f}% vs {rank_fan_friendly:.1f}%)")

# 3. Based on controversial cases
if controversy_summaries:
    if rank_preferred > percent_preferred:
        recommendations.append(f"Rank method is fairer for controversial cases ({rank_preferred} vs {percent_preferred})")
    else:
        recommendations.append(f"Percent method is fairer for controversial cases ({percent_preferred} vs {rank_preferred})")

# 4. Based on judges' choice impact
if 'change_rate' in locals() and change_rate > 0:
    if change_rate > 30:
        recommendations.append(f"Judges' choice significantly impacts outcomes ({change_rate:.1f}% change), adding drama")
    elif change_rate > 15:
        recommendations.append(f"Judges' choice has moderate impact ({change_rate:.1f}% change)")
    else:
        recommendations.append(f"Judges' choice has minimal impact ({change_rate:.1f}% change)")

# 5. Final voting method recommendation
# Calculate overall score for each method
rank_score = 0
percent_score = 0

# Score based on fan-friendliness
rank_score += rank_fan_friendly
percent_score += percent_fan_friendly

# Score based on controversy cases
if controversy_summaries:
    rank_score += rank_preferred * 25  # Weight factor
    percent_score += percent_preferred * 25

# Score based on stability (higher agreement is better for rank method if it's the current method in later seasons)
if agreement_rate > 70:
    # If methods agree most of the time, prefer the simpler method (rank)
    rank_score += 20

final_method = "Rank-based Method" if rank_score > percent_score else "Percent-based Method"

# 6. Judges' choice recommendation
judge_choice_rec = "Include with limitations" if 'change_rate' in locals() and change_rate > 20 else "Optional for drama"

final_recommendations['final_recommendations'] = {
    'recommended_voting_method': final_method,
    'reasoning': recommendations,
    'judges_choice_recommendation': judge_choice_rec,
    'additional_suggestions': [
        "Consider a hybrid system: Use rank method for early weeks, switch to percent for finals",
        "Increase transparency by publishing relative percentages (not absolute numbers)",
        "Implement weighted scoring: Judges 60%, Fans 40% for more balanced outcomes",
        "Add audience engagement metrics to complement fan votes"
    ]
}

# Convert to serializable format
final_recommendations_serializable = convert_to_serializable(final_recommendations)

# Output final recommendations
log_message("\n" + "-"*60)
log_message("SUMMARY OF FINDINGS AND RECOMMENDATIONS")
log_message("-"*60)

log_message(f"\n1. METHOD COMPARISON:")
log_message(f"   • Methods agree in {agreement_rate:.1f}% of cases")
log_message(f"   • Rank method favors fan favorites in {rank_fan_friendly:.1f}% of disagreements")
log_message(f"   • Percent method favors fan favorites in {percent_fan_friendly:.1f}% of disagreements")

log_message(f"\n2. CONTROVERSIAL CASES ANALYSIS:")
for summary in controversy_summaries:
    log_message(f"   • {summary['player']} (Season {summary['season']}):")
    log_message(f"     - Final placement: {summary['final_placement']}")
    log_message(f"     - Weeks with lowest judge score: {summary['weeks_with_lowest_judge']}")
    log_message(f"     - Rank method elimination risk: {summary['rank_elimination_risk']:.1f}%")
    log_message(f"     - Percent method elimination risk: {summary['percent_elimination_risk']:.1f}%")
    log_message(f"     - Fairer method: {summary['preferred_method']}")

log_message(f"\n3. JUDGES' CHOICE IMPACT:")
if 'change_rate' in locals():
    log_message(f"   • Would change outcomes in {change_rate:.1f}% of weeks")

log_message(f"\n4. FINAL RECOMMENDATIONS:")
log_message(f"   • Recommended Voting Method: {final_method}")
log_message(f"   • Judges' Choice Mechanism: {judge_choice_rec}")
log_message(f"\n   Key Reasoning:")
for i, reason in enumerate(recommendations, 1):
    log_message(f"     {i}. {reason}")
log_message(f"\n   Additional Suggestions:")
for i, suggestion in enumerate(final_recommendations_serializable['final_recommendations']['additional_suggestions'], 1):
    log_message(f"     {i}. {suggestion}")

# Save recommendations to JSON
with open(output_dir / 'final_recommendations.json', 'w', encoding='utf-8') as f:
    json.dump(final_recommendations_serializable, f, indent=2, ensure_ascii=False)

log_message(f"\nDetailed recommendations saved to: {output_dir / 'final_recommendations.json'}")

# ==================== 生成总结报告 ====================
log_message("\n" + "="*80)
log_message("ANALYSIS COMPLETED SUCCESSFULLY")
log_message("="*80)

# List all generated files
log_message(f"\nGenerated output files in '{output_dir}/' directory:")
for file in output_dir.glob("*"):
    log_message(f"  • {file.name}")

log_message(f"\nAnalysis log saved to: analysis_log.txt")

# Close log file
sys.stdout = original_stdout
log_file.close()

print("\n" + "="*80)
print("Analysis completed!")
print(f"Check 'analysis_log.txt' for detailed logs")
print(f"Check '{output_dir}/' directory for visualizations and results")
print("="*80)