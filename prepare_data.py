"""清理 seaborn 的 Titanic 資料集，匯出模型所需欄位。"""

from pathlib import Path

import seaborn as sns


CSV_PATH = Path(__file__).with_name("titanic_clean.csv")
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare"]
SEX_CODES = {"male": 0, "female": 1}
TARGET = "survived"


def export_data():
    raw = sns.load_dataset("titanic")
    # 只保留表單會使用的特徵與生存標籤。
    data = raw[[TARGET, *FEATURES]].copy()
    # 將性別轉為數值，並用年齡中位數保留缺少年齡的乘客。
    data["sex"] = data["sex"].map(SEX_CODES)
    data["age"] = data["age"].fillna(data["age"].median())
    data = data.dropna().astype({"sex": int})
    data.to_csv(CSV_PATH, index=False)
    print(f"已匯出 {len(data)} 筆資料至 {CSV_PATH.name}")


if __name__ == "__main__":
    export_data()
