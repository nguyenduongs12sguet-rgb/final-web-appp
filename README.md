# Rice Yield Scenario Studio

Ứng dụng Flask này đọc trực tiếp file `data/Rice_Yield_LSTM_Ready_To_Train.csv` và cung cấp một giao diện web để thử các kịch bản năng suất lúa theo từng `Dist Code`.

## Điểm đã chỉnh lại
- Tách HTML ra `templates/index.html` để dễ bảo trì hơn.
- Giao diện mới bám đúng predictor hiện có: baseline lịch sử + điều chỉnh theo feature scenario.
- Frontend chỉ làm nổi bật các biến quan trọng, có preset nhanh, cảnh báo khi nhập ngoài vùng dữ liệu và giải thích vì sao dự báo tăng/giảm.
- Biểu đồ lịch sử không còn phụ thuộc CDN ngoài.

## Lưu ý về model
- Thư mục hiện không chứa artifact model train sẵn.
- Backend trong `model_service.py` đang dùng một predictor dạng scenario regression, không phải file LSTM production đã huấn luyện sẵn.
- Chỉ số backtest hiện được tính trực tiếp trong lúc app khởi động.

## Chạy ứng dụng
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Mở trình duyệt tại `http://127.0.0.1:5000`.
