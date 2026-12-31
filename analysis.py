
import pandas as pd

from scipy.stats import mannwhitneyu
from statsmodels.stats.proportion import proportions_ztest


# ==================================================
# 1. 数据读取与初步检查
# ==================================================

df = pd.read_csv('cookie_cats.csv')

print("========== 1. 数据读取与初步检查 ==========")

print("\n数据预览：")
print(df.head())

print("\n数据规模：")
print(df.shape)

print("\n数据基本信息：")
df.info()

print("\n数据类型：")
print(df.dtypes)

print("\n重复行数量：")
print(df.duplicated().sum())

print("\n重复玩家ID数量：")
print(df['userid'].duplicated().sum())

print("\n各实验组人数：")
print(df['version'].value_counts())


# ==================================================
# 2. 游戏参与程度与极端值分析
# ==================================================

print("\n========== 2. 游戏参与程度分析 ==========")

print("\n游戏回合数总体描述统计：")
print(df['sum_gamerounds'].describe())

print("\n不同实验组的游戏回合数描述统计：")
print(
    df.groupby('version')['sum_gamerounds']
    .describe()
)

print("\n游戏回合数最高的10名玩家：")
print(
    df.sort_values(
        by='sum_gamerounds',
        ascending=False
    ).head(10)
)

print("\n游戏回合数超过1000的玩家数量：")
print((df['sum_gamerounds'] > 1000).sum())

# 敏感性分析：观察极端值对平均回合数的影响
df_filtered = df[df['sum_gamerounds'] <= 1000]

print("\n保留全部玩家时的平均游戏回合数：")
print(df.groupby('version')['sum_gamerounds'].mean())

print("\n排除超过1000回合玩家后的平均游戏回合数：")
print(
    df_filtered.groupby('version')['sum_gamerounds']
    .mean()
)


# ==================================================
# 3. Gate 30 与 Gate 40 游戏参与程度比较
# ==================================================

print("\n========== 3. 两组游戏参与程度比较 ==========")

rounds_comparison = (
    df.groupby('version')['sum_gamerounds']
    .agg(['count', 'mean', 'median', 'std', 'min', 'max'])
)

print("\n两组游戏回合数描述统计：")
print(rounds_comparison.round(2))

quantiles = (
    df.groupby('version')['sum_gamerounds']
    .quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    .unstack()
)

print("\n两组游戏回合数分位数：")
print(quantiles.round(2))

# 提取两组游戏回合数
gate30 = df[df['version'] == 'gate_30']['sum_gamerounds']
gate40 = df[df['version'] == 'gate_40']['sum_gamerounds']

# Mann-Whitney U 检验
u_stat, p_value = mannwhitneyu(
    gate30,
    gate40,
    alternative='two-sided'
)

print("\nMann-Whitney U 检验结果：")
print("U统计量：", u_stat)
print("P值：", p_value)

# Cliff's Delta 效应量
n1 = len(gate30)
n2 = len(gate40)

cliffs_delta = 2 * u_stat / (n1 * n2) - 1

print("\nCliff's Delta：", round(cliffs_delta, 6))


# ==================================================
# 4. D1 与 D7 留存率分析
# ==================================================

print("\n========== 4. 玩家留存率分析 ==========")

# D1 留存率
d1_retention = (
    df.groupby('version')['retention_1']
    .agg(['sum', 'count', 'mean'])
)

d1_retention['mean'] *= 100

print("\n各实验组D1留存情况（%）：")
print(d1_retention.round(2))

# D7 留存率
d7_retention = (
    df.groupby('version')['retention_7']
    .agg(['sum', 'count', 'mean'])
)

d7_retention['mean'] *= 100

print("\n各实验组D7留存情况（%）：")
print(d7_retention.round(2))

# 计算D1和D7留存率的绝对差异和相对差异
d1_rates = df.groupby('version')['retention_1'].mean()
d7_rates = df.groupby('version')['retention_7'].mean()

d1_absolute_diff = (
    d1_rates['gate_30'] - d1_rates['gate_40']
) * 100

d7_absolute_diff = (
    d7_rates['gate_30'] - d7_rates['gate_40']
) * 100

d1_relative_diff = (
    d1_rates['gate_30'] / d1_rates['gate_40'] - 1
) * 100

d7_relative_diff = (
    d7_rates['gate_30'] / d7_rates['gate_40'] - 1
) * 100

print("\nD1留存率绝对差异（Gate 30 - Gate 40）：")
print(round(d1_absolute_diff, 2), "个百分点")

print("D1留存率相对差异：")
print(round(d1_relative_diff, 2), "%")

print("\nD7留存率绝对差异（Gate 30 - Gate 40）：")
print(round(d7_absolute_diff, 2), "个百分点")

print("D7留存率相对差异：")
print(round(d7_relative_diff, 2), "%")


# ==================================================
# 5. D1 与 D7 留存率两比例 Z 检验
# ==================================================

print("\n========== 5. 留存率显著性检验 ==========")

# D1 留存率检验
count_d1 = df.groupby('version')['retention_1'].sum()
nobs_d1 = df.groupby('version')['retention_1'].count()

z_stat_d1, p_value_d1 = proportions_ztest(
    count=count_d1,
    nobs=nobs_d1
)

print("\nD1留存率统计检验结果：")
print("Z统计量：", z_stat_d1)
print("P值：", p_value_d1)

# D7 留存率检验
count_d7 = df.groupby('version')['retention_7'].sum()
nobs_d7 = df.groupby('version')['retention_7'].count()

z_stat_d7, p_value_d7 = proportions_ztest(
    count=count_d7,
    nobs=nobs_d7
)

print("\nD7留存率统计检验结果：")
print("Z统计量：", z_stat_d7)
print("P值：", p_value_d7)


# ==================================================
# 6. 零回合玩家探索性分析
# ==================================================

print("\n========== 6. 零回合玩家分析 ==========")

zero_rounds = df[df['sum_gamerounds'] == 0]

played = df[df['sum_gamerounds'] > 0].copy()

print("\n零回合玩家人数：", len(zero_rounds))
print("至少进行过一局游戏的玩家人数：", len(played))

print("\n零回合玩家占比：")
print(round(len(zero_rounds) / len(df) * 100, 2), "%")

print("\n各实验组零回合玩家人数：")
print(zero_rounds.groupby('version')['userid'].count())

print("\n各实验组零回合玩家D7回访人数：")
print(zero_rounds.groupby('version')['retention_7'].sum())

print("\n各实验组零回合玩家D7留存率（%）：")
print(
    (zero_rounds.groupby('version')['retention_7'].mean() * 100)
    .round(3)
)


# ==================================================
# 7. 有游戏行为玩家的参与程度分析
# ==================================================

print("\n========== 7. 有游戏行为玩家分析 ==========")

print("\n有游戏行为玩家的游戏回合数描述统计：")
print(
    played.groupby('version')['sum_gamerounds']
    .describe()
)

print("\n有游戏行为玩家的D7留存率（%）：")
print(
    (played.groupby('version')['retention_7'].mean() * 100)
    .round(2)
)

print("\n有游戏行为玩家的游戏回合数分位数：")
print(
    played['sum_gamerounds'].quantile(
        [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
)


# ==================================================
# 8. 不同参与程度玩家的留存关联分析
# ==================================================

print("\n========== 8. 参与程度与留存关联分析 ==========")

# 根据有游戏行为玩家的回合数划分参与程度
def classify_player(rounds):
    if rounds <= 6:
        return '低参与组'
    elif rounds <= 18:
        return '中低参与组'
    elif rounds <= 54:
        return '中高参与组'
    else:
        return '高参与组'


played['activity_group'] = played['sum_gamerounds'].apply(
    classify_player
)

print("\n各参与程度组玩家人数：")
print(played['activity_group'].value_counts().sort_index())

# 不同参与程度玩家的D7留存情况
activity_retention = (
    played.groupby('activity_group')['retention_7']
    .agg(['count', 'sum', 'mean'])
)

activity_retention['mean'] *= 100

print("\n不同参与程度玩家的D7留存情况（%）：")
print(activity_retention.round(2))

# 不同参与程度下，各实验组的D7留存情况
group_retention = (
    played.groupby(['activity_group', 'version'])['retention_7']
    .agg(['count', 'sum', 'mean'])
)

group_retention['mean'] *= 100

print("\n不同参与程度下，各实验组的D7留存情况（%）：")
print(group_retention.round(2))

# 注意：以下是实验后行为分组，只用于探索关联，
# 不能解释为Gate设置对不同参与程度玩家的因果效果。

for group in ['低参与组', '中低参与组', '中高参与组', '高参与组']:

    group_data = played[played['activity_group'] == group]

    count = group_data.groupby('version')['retention_7'].sum()
    nobs = group_data.groupby('version')['retention_7'].count()

    z_stat, p_value = proportions_ztest(
        count=count,
        nobs=nobs
    )

    print(f"\n{group}探索性检验结果：")
    print("Z统计量：", round(z_stat, 4))
    print("P值：", round(p_value, 6))


# ==================================================
# 9. 分析结束
# ==================================================

print("\n========== Cookie Cats A/B Test 分析完成 ==========")
