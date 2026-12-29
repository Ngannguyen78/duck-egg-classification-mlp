# Phân loại Trứng Vịt Lộn và Trứng Vịt Vữa bằng Mạng MLP

Hệ thống thị giác máy tính kết hợp Mạng nơ-ron nhân tạo truyền thẳng nhiều lớp (**MLP**) nhằm phân loại tự động trứng vịt lộn và trứng vịt vữa từ ảnh soi đèn không phá hủy.

## Tổng quan phương pháp

* **Tiền xử lý & Lọc nhiễu:** Chuẩn hóa ảnh về kích thước $250 \times 250$, áp dụng mặt nạ trong không gian màu **HSV** để loại bỏ nền tối và vùng chói đèn LED.
* **Trích xuất đặc trưng:** Tính toán bộ **8 đặc trưng** đại diện cho sắc độ và độ truyền sáng ($\mu_R, \mu_G, \mu_B, \sigma_R, \sigma_G, \sigma_B, \mu_{Gray}, R_{Dark}$).
* **Mô hình & Chống rò rỉ dữ liệu:** Kiến trúc mạng gọn nhẹ **8–5–2** (57 tham số, hàm truyền `tansig`/`softmax`), huấn luyện bằng giải thuật **Levenberg-Marquardt (`trainlm`)**. Dữ liệu được phân chia độc lập theo từng quả trứng (`divideind`, `rng(42)`) và chỉ ước lượng chuẩn hóa `mapminmax` trên tập huấn luyện.

## Kết quả thực nghiệm

Bộ dữ liệu gồm **536 ảnh thực tế** (506 ảnh phát triển từ 19 quả trứng và 30 ảnh kiểm thử độc lập).

| Tập dữ liệu | Quy mô | Độ chính xác | Ghi chú |
| :--- | :--- | :---: | :--- |
| **Test** | 97 ảnh (3 quả) | **94,85%** (92/97) | Hội tụ tại epoch 9 (Best Val MSE: $6{,}846 \times 10^{-9}$) |
| **Test_Demo** | 30 ảnh độc lập | **100,00%** (30/30) | Độ tin cậy dự đoán: 99,97% – 100,00% |

## Cấu trúc kho lưu trữ

```text
duck-egg-classification-mlp/
├── README.md
├── docs/
│   └── Phan_loai_trung_vit_MLP.pdf    # Báo cáo chi tiết nghiên cứu
├── src/
│   ├── splitByEgg.m                   # Phân chia dữ liệu theo đối tượng quả trứng
│   ├── step1_extract_features.m       # Tiền xử lý HSV và trích xuất 8 đặc trưng
│   ├── step2_train_ann.m              # Huấn luyện mô hình MLP 8-5-2
│   ├── step3_demo_test.m              # Kiểm thử độc lập trên tập Test_Demo
│   └── step4_compare_hidden.m         # Khảo sát các cấu trúc lớp ẩn
├── models/
│   └── trained_egg_ann.mat            # Mô hình MLP đã huấn luyện sẵn
└── data/
    └── Test_Demo/                     # 30 ảnh kiểm thử độc lập
```