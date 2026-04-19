import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import Huber
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam

# =========================
# 1. Đọc và tiền xử lý dữ liệu NASA
# =========================
file_path = r"C:\Users\ht\Downloads\Rice_Yield_LSTM_Final_NASA.csv"
df = pd.read_csv(file_path)

print("Kích thước dữ liệu ban đầu:", df.shape)

target_col = "RICE YIELD (Kg per ha)"

# Chỉ bỏ các cột đất tĩnh cũ, không bỏ NASA_Soil_Moisture
cols_to_drop = ['Soil_0', 'Soil_1', 'Soil_2']
df.drop(columns=cols_to_drop, inplace=True, errors='ignore')

# Chuyển các cột runoff dễ lỗi về số
for col in ['Runoff_June', 'Runoff_July', 'Runoff_Aug']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Chuyển toàn bộ cột numeric-like về số nếu có thể
exclude_cols = ['State Name', 'Dist Name']
for col in df.columns:
    if col not in exclude_cols:
        df[col] = pd.to_numeric(df[col], errors='ignore')

# Xác định các cột số
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Điền missing cho các cột số, trừ target
for col in numeric_cols:
    if col != target_col:
        df[col] = df[col].fillna(df[col].median())

# Bỏ các dòng thiếu target, Dist Code, Year
df = df.dropna(subset=[target_col, 'Dist Code', 'Year']).copy()

# Ép kiểu cho chắc
df['Dist Code'] = pd.to_numeric(df['Dist Code'], errors='coerce')
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df = df.dropna(subset=['Dist Code', 'Year']).copy()
df['Dist Code'] = df['Dist Code'].astype(int)
df['Year'] = df['Year'].astype(int)

print("Kích thước dữ liệu sau làm sạch:", df.shape)

# =========================
# 2. Hàm đánh giá
# =========================
def evaluate_metrics(y_true, y_pred):
    y_true = np.array(y_true).reshape(-1)
    y_pred = np.array(y_pred).reshape(-1)

    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))
    }

# =========================
# 3. Tạo sequence theo từng huyện
# =========================
def create_sequences_by_district(data, feature_cols, target_col, time_steps=3):
    X, y, target_years = [], [], []

    for dist_code, group in data.groupby("Dist Code"):
        group = group.sort_values("Year").reset_index(drop=True)

        if len(group) <= time_steps:
            continue

        feature_values = group[feature_cols].values
        target_values = group[target_col].values
        years = group["Year"].values

        for i in range(time_steps, len(group)):
            X.append(feature_values[i - time_steps:i])
            y.append(target_values[i])
            target_years.append(years[i])

    return np.array(X), np.array(y), np.array(target_years)

# =========================
# 4. Train LSTM với dữ liệu NASA
# =========================
def train_lstm_nasa(data, time_steps=3):
    print("\n--- ĐANG HUẤN LUYỆN LSTM VỚI FILE NASA ---")

    data = data.sort_values(["Dist Code", "Year"]).copy()

    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in ["Dist Code", "Year", target_col]]

    print(f"Số feature dùng cho LSTM: {len(feature_cols)}")

    years = sorted(data["Year"].unique())
    print("Các năm trong dữ liệu:", years)

    # Chia giống logic cũ
    train_years = years[:18]
    valid_years = years[18:22]
    test_years = years[22:]

    print("Train years:", train_years)
    print("Valid years:", valid_years)
    print("Test years :", test_years)

    train_df_for_scaler = data[data["Year"].isin(train_years)].copy()

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    scaler_X.fit(train_df_for_scaler[feature_cols])
    scaler_y.fit(train_df_for_scaler[[target_col]])

    scaled_data = data.copy()
    scaled_data[feature_cols] = scaler_X.transform(scaled_data[feature_cols])
    scaled_data[[target_col]] = scaler_y.transform(scaled_data[[target_col]])

    X_all, y_all, seq_years = create_sequences_by_district(
        scaled_data, feature_cols, target_col, time_steps=time_steps
    )

    train_mask = np.isin(seq_years, train_years)
    valid_mask = np.isin(seq_years, valid_years)
    test_mask = np.isin(seq_years, test_years)

    X_train, y_train = X_all[train_mask], y_all[train_mask]
    X_valid, y_valid = X_all[valid_mask], y_all[valid_mask]
    X_test, y_test = X_all[test_mask], y_all[test_mask]

    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"X_valid: {X_valid.shape}, y_valid: {y_valid.shape}")
    print(f"X_test : {X_test.shape}, y_test : {y_test.shape}")

    model = Sequential([
        Input(shape=(X_train.shape[1], X_train.shape[2])),
        LSTM(128, activation="tanh", return_sequences=True, kernel_regularizer=l2(0.0001)),
        Dropout(0.1),
        LSTM(64, activation="tanh", kernel_regularizer=l2(0.0001)),
        Dropout(0.1),
        Dense(32, activation="relu"),
        Dense(1)
    ])

    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss=Huber(delta=1.5))

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=12,
        restore_best_weights=True
    )

    history = model.fit(
        X_train, y_train,
        epochs=150,
        batch_size=32,
        validation_data=(X_valid, y_valid),
        callbacks=[early_stop],
        verbose=1
    )

    y_pred_scaled = model.predict(X_test, verbose=0)

    y_pred = scaler_y.inverse_transform(y_pred_scaled).reshape(-1)
    y_test_actual = scaler_y.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)

    metrics = evaluate_metrics(y_test_actual, y_pred)
    print("\nKết quả LSTM NASA:", metrics)

    return model, history, metrics, y_test_actual, y_pred

# =========================
# 5. Vẽ biểu đồ
# =========================
def plot_training_history(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history.history['loss'], label='Train Loss (Huber)')
    plt.plot(history.history['val_loss'], label='Validation Loss (Huber)')
    plt.title('Quá trình học của mô hình LSTM NASA')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_actual_vs_predicted_lstm(y_true, y_pred):
    sample_size = min(len(y_true), 200)
    plt.figure(figsize=(12, 5))
    plt.plot(y_true[:sample_size], label="Actual Yield", alpha=0.8, linewidth=2)
    plt.plot(y_pred[:sample_size], label="LSTM Predicted", linestyle='--', alpha=0.9, color='red')
    plt.title("LSTM NASA: Năng suất thực tế vs dự báo")
    plt.xlabel("Test Samples")
    plt.ylabel("Rice Yield (Kg per ha)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# =========================
# 6. Main
# =========================
if __name__ == "__main__":
    lstm_model, history, lstm_metrics, lstm_y_true, lstm_y_pred = train_lstm_nasa(df, time_steps=3)

    print("\n===== TỔNG KẾT KẾT QUẢ LSTM NASA =====")
    print(f"R2 Score: {lstm_metrics['R2']:.4f}")
    print(f"MAE: {lstm_metrics['MAE']:.2f} Kg/ha")
    print(f"RMSE: {lstm_metrics['RMSE']:.2f} Kg/ha")

    plot_training_history(history)
    plot_actual_vs_predicted_lstm(lstm_y_true, lstm_y_pred)