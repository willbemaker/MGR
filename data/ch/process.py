import pandas as pd
from sklearn.model_selection import train_test_split

# 读取原始CSV文件
input_file = "/home/lisongze/TEXTOIR_z/data/ch/ch-sims-ch.csv"  # 替换为你的输入文件路径
output_train = "/home/lisongze/TEXTOIR_z/data/ch/train.tsv"
output_val = "/home/lisongze/TEXTOIR_z/data/ch/dev.tsv"
output_test = "/home/lisongze/TEXTOIR_z/data/ch/test.tsv"

# 1. 读取数据
df = pd.read_csv(input_file)

# 2. 筛选只保留指定的三种label
valid_labels = ["解释", "怀疑", "批评"]
df = df[df["Intent"].isin(valid_labels)]

# 3. 删除不需要的列，重命名列
df = df.drop(columns=["Dataset", "file_name"])
df = df.rename(columns={"Utterance": "text", "Intent": "label"})

# 4. 按比例分割数据 (8:1:1)
# 先分割出训练集(80%)
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

# 再将剩余部分按1:1分割为验证集和测试集
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"])

# 5. 保存为TSV文件
train_df.to_csv(output_train, sep='\t', index=False)
val_df.to_csv(output_val, sep='\t', index=False)
test_df.to_csv(output_test, sep='\t', index=False)

# 6. 打印统计信息
print(f"总数据量: {len(df)}")
print(f"训练集: {len(train_df)} ({len(train_df)/len(df):.1%})")
print(f"验证集: {len(val_df)} ({len(val_df)/len(df):.1%})")
print(f"测试集: {len(test_df)} ({len(test_df)/len(df):.1%})")
print("\n各label分布:")
print("\n训练集:")
print(train_df["label"].value_counts())
print("\n验证集:")
print(val_df["label"].value_counts())
print("\n测试集:")
print(test_df["label"].value_counts())