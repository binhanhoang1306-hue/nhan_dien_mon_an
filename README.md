# Xây dựng hệ thống phân loại món ăn đặc trưng miền Bắc Việt Nam qua hình ảnh sử dụng Random Forest kết hợp SVM (Soft Voting)

## Pipeline chính

Ứng dụng web dùng pipeline MobileNetV2 + HSV làm pipeline chính:

1. Resize có padding, hiệu chỉnh sáng CLAHE.
2. Ghép embedding 1.280 chiều từ MobileNetV2 ImageNet với histogram HSV 96 chiều.
3. Fit `StandardScaler` và PCA 95% chỉ trên tập train; web nạp cùng extractor và pipeline đã huấn luyện.
4. Chỉ tăng cường ảnh train bằng một biến thể nhẹ (lật, xoay/zoom, đổi sáng) cho mỗi ảnh gốc; validation và test không augmentation.
5. Dùng validation để chọn tham số Random Forest, SVM và trọng số SoftVoting; mô hình chính trên Web sử dụng **Soft Voting (`Random Forest 66,7%` + `SVM 33,3%`, trọng số `[2, 1]`)** trong đó Random Forest đóng vai trò chính còn SVM hỗ trợ tinh chỉnh ranh giới phân tách. Chỉ dùng test để đánh giá cuối.
6. Ghi báo cáo chất lượng ảnh để rà soát thủ công, không tự động loại ảnh chỉ vì bị nghi mờ hoặc lệch sáng.

HSV + HOG + LBP + GLCM vẫn được trích xuất làm baseline truyền thống và được so sánh với pipeline chính trên cùng tập test. Các kết quả được ghi vào `reports/model_comparison.csv` và `reports/ablation_results.csv`.

Các lớp được lấy từ thư mục con hiện có trong `dataset/Images`. Ảnh tải lên thử nghiệm trong `web/static/uploads` và các artifact huấn luyện không được đưa vào Git.

## Cài đặt và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_production_model.py
python notebooks\04_modeling.py
python notebooks\05_evaluation.py
python web\app.py
```

`train_production_model.py` tải dataset riêng tư từ Kaggle (`bnhanhongth/group3-food-images`) khi bắt đầu huấn luyện. Cần cài `requirements.txt` và cấu hình Kaggle API credentials tại `%USERPROFILE%\.kaggle\kaggle.json`; không đưa token vào project hoặc Git. Dataset và bản giải nén được lưu trong cache ngoài project. Có thể chọn một bộ dữ liệu local thay bằng cách đặt `FOOD_DATASET_DIR` trỏ tới thư mục chứa các thư mục lớp món ăn.

Huấn luyện tải pretrained weights MobileNetV2 ImageNet nếu chưa có trong cache, loại bản trùng chính xác và bỏ các ảnh trùng nhưng mang nhãn mâu thuẫn. Ảnh được chia train/validation/test trước khi augmentation; các danh sách split lưu ở `data/splits/`, còn báo cáo ảnh hỏng, nhỏ, mờ hoặc quá sáng/tối lưu ở `reports/dataset_quality_audit.csv` để người dùng rà soát. Các tham số đã chọn được ghi ở `models/training_config.json`. Sau đó tạo `models/`, `data/features/` và các báo cáo CSV trong `reports/`. Các thư mục này được bỏ qua bởi Git. Trên máy mới, hãy chạy huấn luyện trước khi dùng chức năng phân loại; nếu chưa có model, web vẫn mở được nhưng API trả lỗi dịch vụ chưa sẵn sàng thay vì trả kết quả giả.

## Chia sẻ model để chỉ chạy phân loại

Sau khi huấn luyện thành công, có thể đặt cache ra ổ D rồi đóng gói:

```powershell
$env:FOOD_DATA_CACHE = 'D:\Nhan_dien_mon_an_cache'
python prepare_model_artifacts.py
```

Lệnh đóng gói nguyên trạng `SoftVoting.joblib`, feature pipeline, MobileNetV2 weights, feature config và label map thành `inference-artifacts.zip` trong thư mục cache. Tạo một Kaggle Dataset riêng tư (mặc định handle `bnhanhongth/group3-food-models`) và tải ZIP này lên; không thêm model vào dataset ảnh.

Trên máy khác, cài `requirements.txt`, cấu hình Kaggle API credentials và cấp quyền đọc dataset model cho tài khoản đó. Có thể đặt cùng biến `FOOD_DATA_CACHE` để dữ liệu tải về nằm trên ổ D, sau đó chạy `python download_model_artifacts.py` để cài các file model rồi chạy `python web\app.py`. Không cần tải dataset ảnh hay chạy training. Nếu slug Kaggle khác mặc định, đặt biến `KAGGLE_MODEL_DATASET` thành `owner/dataset-slug`.

Web dùng khóa phiên ngẫu nhiên tạm thời nếu chưa đặt `FLASK_SECRET_KEY`. Khi triển khai, hãy cấu hình biến môi trường này bằng giá trị bí mật riêng; chỉ bật chế độ debug cục bộ bằng `FLASK_DEBUG=1`.

Ảnh tiền xử lý không được lưu thành bản sao: mỗi ảnh được sửa hướng EXIF, chuyển RGB, resize giữ tỉ lệ và đệm thành 224×224, sau đó cân bằng sáng bằng CLAHE trên kênh L của Lab. Ảnh đã xử lý chỉ tồn tại trong bộ nhớ để trích đặc trưng; `data/features/` chứa các vector đầu vào của mô hình, không phải ảnh.

## Thực nghiệm và biểu đồ

`notebooks/04_modeling.py` chạy GridSearchCV phân tầng 3-fold trên dữ liệu train để đo ảnh hưởng của `C` và `gamma`. `notebooks/05_evaluation.py` chỉ vẽ từ các metric và ablation đã đo trên tập test, không chứa điểm số nhập tay. Chạy lại huấn luyện sẽ ghi đè các kết quả hiện tại.

Để đánh giá lại model inference đã lưu trên các ảnh test, chạy `python evaluate_production_test_set.py`. Tập test phải còn truy cập được tại các đường dẫn trong `data/splits/test.csv`. Lệnh tạo báo cáo precision/recall/F1 theo lớp, confusion matrix và danh sách ảnh dự đoán sai trong `reports/`.

`reports/dataset_label_review.csv` ghi lại một số ảnh cần người dùng kiểm tra nhãn thủ công. Đây chỉ là nghi vấn từ ảnh và kết quả model, không phải xác nhận nhãn sai; hãy đối chiếu nguồn ảnh trước khi chỉnh dataset.

## Dữ liệu

Dataset không được đưa vào các commit mới; bản nguồn nằm trên Kaggle. Việc bỏ dataset khỏi các commit mới không làm nhỏ lịch sử Git của những commit cũ đã chứa ảnh.

