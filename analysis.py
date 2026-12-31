import pandas as pd
from scipy.stats import chi2_contingency

# ==============================
# 1. 数据读取与初步检查
# ==============================

# 读取 CSV 文件
df = pd.read_csv('cookie_cats.csv')

# 查看前 5 行数据
print("数据预览：")
print(df.head())

# 查看数据规模
print("数据规模：")
print(df.shape)

# 查看数据基本信息
print("数据基本信息：")
df.info()

# 查看各字段的数据类型
print("数据类型：")
print(df.dtypes)

# 检查重复行
print("重复行数量：")
print(df.duplicated().sum())

# 检查重复玩家ID
print("重复玩家ID数量：")
print(df['userid'].duplicated().sum())

# 统计不同实验版本的玩家数量
print("各实验组人数：")
print(df['version'].value_counts())

# 查看游戏回合数的描述性统计
print("游戏回合数统计：")
print(df['sum_gamerounds'].describe())

# 按实验版本分组，计算游戏回合数统计
print("不同实验组的游戏回合数统计：")

print(
    df.groupby('version')['sum_gamerounds'].describe()
)

# 查看游戏回合数最高的10名玩家
print("游戏回合数最高的10名玩家：")

print(
    df.sort_values(
        by='sum_gamerounds',
        ascending=False
    ).head(10)
)

# 统计游戏回合数超过1000的玩家数量
print("游戏回合数超过1000的玩家数量：")

print(
    (df['sum_gamerounds'] > 1000).sum()
)

# 根据游戏回合数划分玩家活跃度
def classify_player(rounds):
    if rounds == 0:
        return '0回合'
    elif rounds <= 10:
        return '低活跃'
    elif rounds <= 50:
        return '中等活跃'
    else:
        return '高活跃'

df['activity_level'] = df['sum_gamerounds'].apply(classify_player)

print("玩家活跃度分层结果：")
print(df['activity_level'].value_counts())

# 比较不同实验组的玩家活跃度分布
print("不同实验组的活跃度人数：")

print(
    pd.crosstab(
        df['version'],
        df['activity_level']
    )
)

# 计算不同实验组中各活跃度层级的占比
print("不同实验组的活跃度占比：")

activity_ratio = pd.crosstab(
    df['version'],
    df['activity_level'],
    normalize='index'
)

print(activity_ratio)

# 转换为百分比
print("百分比形式：")
print(activity_ratio * 100)

# 按实验版本计算次日留存率
retention_1 = df.groupby('version')['retention_1'].agg(
    ['sum', 'count', 'mean']
)

print("不同实验组的次日留存情况：")
print(retention_1)

# 按实验版本计算7日留存率
retention_7 = df.groupby('version')['retention_7'].agg(
    ['sum', 'count', 'mean']
)

print("不同实验组的7日留存情况：")
print(retention_7)

from scipy.stats import chi2_contingency

# 统计两个实验组的次日留存情况
table_1 = pd.crosstab(
    df['version'],
    df['retention_1']
)

print("次日留存列联表：")
print(table_1)

# 进行卡方检验
chi2_1, p_1, dof_1, expected_1 = chi2_contingency(table_1)

print("次日留存卡方检验结果：")
print("卡方统计量：", chi2_1)
print("P值：", p_1)

# 统计两个实验组的7日留存情况
table_7 = pd.crosstab(
    df['version'],
    df['retention_7']
)

print("7日留存列联表：")
print(table_7)

# 进行卡方检验
chi2_7, p_7, dof_7, expected_7 = chi2_contingency(table_7)

print("7日留存卡方检验结果：")
print("卡方统计量：", chi2_7)
print("P值：", p_7)

# 获取两个实验组的7日留存率
retention_7_rate = df.groupby('version')['retention_7'].mean()

# 计算绝对差异（百分点）
absolute_diff = (
    retention_7_rate['gate_30']
    - retention_7_rate['gate_40']
) * 100

# 计算相对提升幅度
relative_diff = (
    retention_7_rate['gate_30']
    / retention_7_rate['gate_40'] - 1
) * 100

print("7日留存率绝对差异：", absolute_diff, "个百分点")
print("7日留存率相对提升：", relative_diff, "%")
# 按版本和活跃程度，计算7日留存率
activity_retention = df.groupby(
    ['version', 'activity_level']
)['retention_7'].agg(['sum', 'count', 'mean'])

print(activity_retention)

from scipy.stats import chi2_contingency

for level in df['activity_level'].unique():

    # 筛选当前活跃程度的玩家
    subset = df[df['activity_level'] == level]

    # 构建版本与7日留存的列联表
    table = pd.crosstab(
        subset['version'],
        subset['retention_7']
    )

    # 卡方检验
    chi2, p, dof, expected = chi2_contingency(table)

    print(f'\n活跃程度：{level}')
    print(table)
    print('P值：', p)

    