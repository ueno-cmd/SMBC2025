import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import holidays
import warnings

warnings.filterwarnings("ignore")


def feature_engineering(df):
    """
    特徴量エンジニアリング関数
    :param df:
    :return:
    """
    # 時刻系特徴量
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["date"] = df["time"].dt.date  # 日付だけ抽出
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["hour"] = df["time"].dt.hour
    df["weekday"] = df["time"].dt.weekday
    # df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_nighttime"] = df["hour"].apply(lambda x: 1 if 0 <= x <= 5 else 0)
    # df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    # df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)

    # 時間帯分類（抽象→構造→カテゴリ）
    df["hour_group"] = pd.cut(
        df["hour"], bins=[-1, 6, 12, 18, 24],
        labels=["night", "morning", "afternoon", "evening"]
    )

    # weekday × hour 組み合わせ（構造の交差）
    df["hour_weekday_combo"] = df["hour"].astype(str) + "_" + df["weekday"].astype(str)
    le = LabelEncoder()
    df["hour_weekday_combo"] = le.fit_transform(df["hour_weekday_combo"])

    # _weather_main の Label Encoding（手動マッピング）
    # cat_cols = [col for col in df.columns if col.endswith("_weather_main")]
    # for col in cat_cols:
    #     unique_vals = df[col].dropna().unique()
    #     mapping = {val: i for i, val in enumerate(sorted(unique_vals))}
    #     df[col] = df[col].map(mapping)

    # _weather_description の Count Encoding（出現頻度）
    cat_cols_desc = [col for col in df.columns if col.endswith("_weather_description")]
    for col in cat_cols_desc:
        value_counts = df[col].value_counts()
        df[col] = df[col].map(value_counts)

    # _weather_iconのエンコーディング処理
    # for col in [c for c in df.columns if c.endswith("_weather_icon")]:
    #     df[col + "_is_night"] = df[col].str.endswith("n").astype(int)

    # 気温差特徴量を追加
    cities = ["barcelona", "bilbao", "madrid", "seville", "valencia"]

    # 各都市の風速変化量（diff）を平均
    # wind_diff_cols = []
    #
    # for city in cities:
    #     col = f"{city}_wind_speed"
    #     if col in df.columns:
    #         diff_col = f"{col}_diff"
    #         df[diff_col] = df[col].diff().abs()
    #         wind_diff_cols.append(diff_col)
    #
    # if wind_diff_cols:
    #     df["wind_change_speed_mean"] = df[wind_diff_cols].mean(axis=1)

    # 各都市の雲量と風速の平均
    df["clouds_mean"] = df[[f"{c}_clouds_all" for c in cities]].mean(axis=1)
    df["wind_speed_mean"] = df[[f"{c}_wind_speed" for c in cities]].mean(axis=1)

    for city in cities:
        # 気温差
        df[f"{city}_temp_diff"] = df[f"{city}_temp_max"] - df[f"{city}_temp_min"]

        # 温度の6時間ローリング標準偏差
        temp_col = f"{city}_temp"
        df[f"{temp_col}_rolling_std6"] = df[temp_col].rolling(window=6, min_periods=1).std()

        # 平均気温（当日）
        df[f"{city}_temp_mean"] = (df[f"{city}_temp_max"] + df[f"{city}_temp_min"]) / 2

        # 月単位の平均（都市ごとに）
        df["year"] = df["time"].dt.year
        df["month"] = df["time"].dt.month
        temp_mean_col = f"{city}_temp_mean"

        # monthly_avg = df.groupby(
        #     [df["year"], df["month"], df[city + "_temp_mean"]]
        # ).transform("mean")[temp_mean_col]

        # 上の書き方だとエラーになるので、以下のように city も groupby に入れる
        # monthly_avg = df.groupby(
        #     [df["year"], df["month"], df[city + "_temp_mean"]]
        # )[temp_mean_col].transform("mean")

        # ↑でも実際は、以下のように city を groupby に含めた index にしてからが安全
        df["city"] = city  # 一時列
        monthly_avg = df.groupby(["city", "year", "month"])[temp_mean_col].transform("mean")

        df[f"{city}_temp_anomaly"] = df[temp_mean_col] - monthly_avg

        # 各都市の風速 × 発電比率（仮に一律1.0とする）→ 風力発電ポテンシャルの簡易近似
        # wind_speed_cols = [f"{city}_wind_speed" for city in cities]
        # df["_wind_power_potential"] = df[wind_speed_cols].mean(axis=1)

    rain_cloud_products = []
    for city in cities:
        col = f"{city}_clouds_all_rain1h"
        df[col] = df[f"{city}_clouds_all"] * df[f"{city}_rain_1h"]
        rain_cloud_products.append(col)
    # 各都市の平均値を統合特徴量とする
    df["_clouds_rain_potential"] = df[rain_cloud_products].mean(axis=1)

    # ✅ 再エネ比率の追加
    renewable_sources = [
        "generation_solar",
        "generation_wind_onshore",
        "generation_hydro_run_of_river_and_poundage",
        "generation_hydro_water_reservoir",
        "generation_other_renewable",
    ]
    total_generation_cols = [
        col for col in df.columns if col.startswith("generation_")
    ]

    df["total_generation"] = df[total_generation_cols].sum(axis=1)
    df["renewable_generation"] = df[renewable_sources].sum(axis=1)
    df["renewable_ratio"] = df["renewable_generation"] / df["total_generation"]
    df["renewable_ratio"] = df["renewable_ratio"].fillna(0)

    # 祝日のフラグ付け
    # es_holidays = holidays.country_holidays("ES", years=range(2025, 2019))
    # df["is_holiday"] = df["time"].isin(es_holidays).astype(int)

    # 季節（season）フラグ
    def month_to_season(month):
        if month in [12, 1, 2]:
            return 0  # winter
        elif month in [3, 4, 5]:
            return 1  # spring
        elif month in [6, 7, 8]:
            return 2  # summer
        else:
            return 3  # autumn

    df["season"] = df["month"].apply(month_to_season)

    # 体感温度の差分
    for city in ["valencia", "madrid", "bilbao", "barcelona", "seville"]:
        hum_col = f"{city}_humidity"
        # その都市・日ごとの最大 - 最小
        daily_diff = df.groupby("date")[hum_col].agg(lambda x: x.max() - x.min()).rename(
            f"{city}_humidity_diff")
        df = df.merge(daily_diff, left_on="date", right_index=True, how="left")

    # 各都市の humidity_diff の平均を統合指標として使う
    hum_diff_cols = [f"{city}_humidity_diff" for city in
                     ["valencia", "madrid", "bilbao", "barcelona", "seville"]]
    df["_humidity_diff"] = df[hum_diff_cols].mean(axis=1)

    # 太陽光発電の6時間ローリング標準偏差
    df["solar_std_6h"] = df["generation_solar"].rolling(window=6, min_periods=1).std()

    # 不要カラム除去
    drop_cols = [
        "seville_weather_description", "seville_weather_icon", "seville_weather_id",
        "valencia_weather_description", "valencia_weather_icon", "valencia_weather_id",
        "madrid_weather_description", "madrid_weather_icon", "madrid_weather_id",
        "bilbao_weather_description", "bilbao_weather_icon", "bilbao_weather_id",
        "barcelona_weather_description", "barcelona_weather_icon", "barcelona_weather_id",
        "barcelona_clouds_all_rain1h", "bilbao_clouds_all_rain1h", "madrid_clouds_all_rain1h",
        "seville_clouds_all_rain1h", "valencia_clouds_all_rain1h",
        "barcelona_weather_main", "bilbao_weather_main", "madrid_weather_main",
        "seville_weather_main", "valencia_weather_main",
        "valencia_rain_1h", "madrid_rain_1h", "bilbao_rain_1h", "barcelona_rain_1h",
        "seville_rain_1h", "valencia_rain_3h", "madrid_rain_3h", "bilbao_rain_3h",
        "barcelona_rain_3h", "seville_rain_3h", "seville_rain_3h", "valencia_snow_3h",
        "madrid_snow_3h", "bilbao_snow_3h", "barcelona_snow_3h", "seville_snow_3h",
        "valencia_wind_speed", "madrid_wind_speed", "bilbao_wind_speed",
        "barcelona_wind_speed", "seville_wind_speed", "month", "date", "city", "hour",
        "valencia_temp", "madrid_temp", "bilbao_temp", "barcelona_temp", "seville_temp",
        "valencia_temp_mean", "madrid_temp_mean", "bilbao_temp_mean", "barcelona_temp_mean",
        "seville_temp_mean"
    ]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    return df
