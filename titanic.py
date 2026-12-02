"""以隨機森林預測鐵達尼號乘客的生存結果。"""

from io import BytesIO

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

from prepare_data import CSV_PATH, FEATURES, SEX_CODES, TARGET


@st.cache_resource
def train_model(csv_bytes):
    # 以 CSV 內容作為快取依據，重新匯出資料後會重新訓練。
    data = pd.read_csv(BytesIO(csv_bytes))
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(data[FEATURES], data[TARGET])
    return model


def main():
    st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢")
    st.title("鐵達尼號生存預測")
    st.write("輸入乘客資料，查看隨機森林根據歷史資料做出的預測。")

    if not CSV_PATH.is_file():
        st.error("找不到 titanic_clean.csv。請先執行 python prepare_data.py。")
        st.stop()

    model = train_model(CSV_PATH.read_bytes())
    sex_labels = {"male": "男性", "female": "女性"}

    with st.form("passenger"):
        left, right = st.columns(2)
        with left:
            pclass = st.selectbox("艙等", [1, 2, 3], format_func=lambda n: f"{n} 等艙")
            sex = st.selectbox("性別", list(SEX_CODES), format_func=sex_labels.__getitem__)
            age = st.number_input("年齡（歲）", min_value=0.0, value=28.0, step=0.5)
        with right:
            sibsp = st.number_input("同行兄弟姊妹與配偶人數", min_value=0, value=0)
            parch = st.number_input("同行父母與子女人數", min_value=0, value=0)
            fare = st.number_input("票價（英鎊）", min_value=0.0, value=15.0, step=0.5)
        submitted = st.form_submit_button("預測生存結果", type="primary")

    if submitted:
        # 欄位名稱、順序與性別編碼和訓練資料一致。
        passenger = pd.DataFrame(
            [[pclass, SEX_CODES[sex], age, sibsp, parch, fare]],
            columns=FEATURES,
        )
        prediction = model.predict(passenger)[0]
        survival_index = list(model.classes_).index(1)
        probability = model.predict_proba(passenger)[0, survival_index]
        st.metric("預測結果", "生還" if prediction == 1 else "未生還")
        st.write(f"模型估計的生還機率 **{probability:.1%}**")


if __name__ == "__main__":
    main()
