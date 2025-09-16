import pandas as pd

# 读取CSV文件（替换为你的文件路径）
df = pd.read_csv('/home/lisongze/TEXTOIR_z/data/ch/ch-sims-ch.csv')

# 统计 Intent 列
intent_counts = df['Intent'].value_counts()

# 打印结果
print(intent_counts)