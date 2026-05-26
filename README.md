# Recommender System Demo

Demo hệ gợi ý phim MovieLens 10M bằng Streamlit, gồm:

- User-User Collaborative Filtering
- Item-Item Collaborative Filtering
- Content-Based Filtering dựa trên thể loại phim

## Yêu cầu

- Python 3.10+ (khuyến nghị)
- Internet để tải bộ dữ liệu MovieLens 10M lần đầu

## Cài đặt

Mở PowerShell tại thư mục dự án và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu máy của bạn chặn script kích hoạt môi trường ảo, hãy chạy thêm:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Chạy dự án

Khởi động ứng dụng Streamlit bằng lệnh:

```powershell
streamlit run app.py
```

Sau đó mở đường dẫn mà Streamlit in ra, thường là:

```text
http://localhost:8501
```

## Dữ liệu

Ứng dụng dùng dữ liệu MovieLens 10M trong thư mục `data/`.

- Nếu dữ liệu đã có sẵn, ứng dụng sẽ tải và chạy ngay.
- Nếu chưa có, ứng dụng sẽ hiện nút tải dữ liệu ngay trong giao diện.

## Cấu trúc chính

- `app.py`: giao diện Streamlit và các hàm gợi ý
- `movielens_loader.py`: nạp dữ liệu MovieLens
- `download_movielens.py`: tải bộ dữ liệu MovieLens 10M
- `convert_dat_to_csv.py`: chuyển dữ liệu `.dat` sang `.csv`

## Ghi chú

- Lần chạy đầu tiên có thể chậm hơn do cần dựng ma trận và cache dữ liệu.
- Nếu muốn chạy lại từ đầu, có thể xóa thư mục cache nội bộ của Streamlit trong máy.