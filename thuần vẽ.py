import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# =========================
# 1. Đọc và Làm sạch Dữ liệu
# =========================
df = pd.read_csv("data để trainmodel.csv", low_memory=False)

cols_to_fix = ['Runoff_June', 'Runoff_July', 'Runoff_Aug', 'Runoff_Sept']
for col in cols_to_fix:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

df = df.sort_values(['Dist Code', 'Year'])

# =========================
# 2. Feature Engineering
# =========================
df['Yield_Lag1'] = df.groupby('Dist Code')['RICE YIELD (Kg per ha)'].shift(1)
df['Yield_Lag2'] = df.groupby('Dist Code')['RICE YIELD (Kg per ha)'].shift(2)
df['Yield_Rolling_Mean'] = df.groupby('Dist Code')['RICE YIELD (Kg per ha)'].transform(lambda x: x.shift(1).rolling(window=3).mean())

lag_cols = ['Yield_Lag1', 'Yield_Lag2', 'Yield_Rolling_Mean']
df[lag_cols] = df[lag_cols].fillna(df[lag_cols].median())

df = df[df['RICE YIELD (Kg per ha)'] > 200]

features = [
    'Yield_Lag1', 'Yield_Lag2', 'Yield_Rolling_Mean',
    'Lat', 'Lon', 'NPK_Intensity_Total', 'GDD',
    'NASA_Solar_Rad_Kharif_Mean', 'NASA_Soil_Moisture_Kharif_Mean',
    'Rain_June', 'Rain_July', 'Rain_Aug', 'Rain_Sept',
    'Tavg_June', 'Tavg_July', 'Tavg_Aug', 'Tavg_Sept',
    'sand', 'clay', 'soc', 'phh2o'
]
target = "RICE YIELD (Kg per ha)"

# =========================
# 3. Scaling và Tạo Sequence
# =========================
train_years = df[df['Year'] < 2013]['Year'].unique()
valid_years = df[(df['Year'] >= 2013) & (df['Year'] < 2015)]['Year'].unique()
test_years = df[df['Year'] >= 2015]['Year'].unique()

scaler_X = RobustScaler().fit(df[df['Year'].isin(train_years)][features])
scaler_y = RobustScaler().fit(df[df['Year'].isin(train_years)][[target]])

df_scaled = df.copy()
df_scaled[features] = scaler_X.transform(df[features])
df_scaled[[target]] = scaler_y.transform(df[[target]])

def create_sequences(data, feature_cols, target_col, time_steps=3):
    X, y, years_out = [], [], []
    for _, group in data.groupby("Dist Code"):
        if len(group) <= time_steps: continue
        f_vals = group[feature_cols].values
        t_vals = group[target_col].values
        y_vals = group["Year"].values
        for i in range(time_steps, len(group)):
            X.append(f_vals[i-time_steps:i])
            y.append(t_vals[i])
            years_out.append(y_vals[i])
    return np.array(X), np.array(y), np.array(years_out)

X_all, y_all, seq_years = create_sequences(df_scaled, features, target, time_steps=3)

X_train, y_train = X_all[np.isin(seq_years, train_years)], y_all[np.isin(seq_years, train_years)]
X_valid, y_valid = X_all[np.isin(seq_years, valid_years)], y_all[np.isin(seq_years, valid_years)]
X_test, y_test = X_all[np.isin(seq_years, test_years)], y_all[np.isin(seq_years, test_years)]

# =========================
# 4. Huấn luyện Mô hình
# =========================
model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),
    Bidirectional(LSTM(128, return_sequences=True, activation='tanh')),
    Dropout(0.3),
    BatchNormalization(),
    Bidirectional(LSTM(64, activation='tanh')),
    Dropout(0.3),
    Dense(64, activation='swish'),
    Dense(1)
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='huber')

callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

print("\n--- Đang huấn luyện mô hình ---")
model.fit(X_train, y_train, validation_data=(X_valid, y_valid), 
          epochs=100, batch_size=32, callbacks=callbacks, verbose=1)

# Dự báo
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
r2_val = r2_score(y_true, y_pred)

# =========================
# 5. Các hàm vẽ biểu đồ (Cần gọi các hàm này)
# =========================

def plot_all_results(df, features, target, y_true, y_pred, r2):
    # Biểu đồ 1: Heatmap tương quan
    plt.figure(figsize=(12, 8))
    corr_data = df[features + [target]].corr()
    sns.heatmap(corr_data, annot=False, cmap='coolwarm')
    plt.title("1. Ma trận tương quan các yếu tố ảnh hưởng")
    plt.show()

    # Biểu đồ 2: Line plot (100 mẫu)
    plt.figure(figsize=(15, 5))
    plt.plot(y_true[:100], label='Thực tế', marker='o')
    plt.plot(y_pred[:100], label='Dự báo', linestyle='--', color='red')
    plt.title(f"2. So sánh Thực tế vs Dự báo (R2 = {r2:.4f})")
    plt.legend()
    plt.show()

    # Biểu đồ 3: Scatter plot (Độ hội tụ)
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.5, color='teal')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel('Thực tế')
    plt.ylabel('Dự báo')
    plt.title("3. Biểu đồ độ tập trung (Actual vs Predicted)")
    plt.show()

    # Biểu đồ 4: Phân phối sai số (Residuals)
    plt.figure(figsize=(10, 5))
    residuals = y_true - y_pred
    sns.histplot(residuals, kde=True, color='purple')
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title("4. Phân phối sai số (Residuals)")
    plt.show()

# GỌI HÀM TỔNG HỢP ĐỂ XUẤT BIỂU ĐỒ
plot_all_results(df, features, target, y_true, y_pred, r2_val)