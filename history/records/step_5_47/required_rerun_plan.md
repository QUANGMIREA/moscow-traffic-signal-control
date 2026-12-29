# Kế hoạch chạy lại sau 5.47

1. Khóa mã corrected và quy tắc occupancy theo Lane API. Kiểm tra observation 36D/40D, threshold 0,80, dấu pressure, mask và scale. Giữ seed, mạng, reward ngoài occupancy và ngân sách tương đương. Giữ archive và hash của series legacy.
2. Huấn luyện lại các nhánh V2 36D và V3 40D dùng cho kết luận về Neighbor/generalization, cả PPO lẫn Q-learning/DQN, bao gồm QP/QPN nếu dùng so sánh pressure. Ghi checkpoint giữa kỳ để làm lại 5.33 và 5.41. Đánh giá lại các nhánh RL của 5.34–5.40.
3. Chạy lại 5.42 với signed/QN/ABS/SP/ABS-SP đã sửa, khóa selection trên dev và kiểm tra penalty thực sự kích hoạt. Nếu cần đánh giá ngưỡng khác, đăng ký trước lưới và tiêu chí, chỉ dùng dev. Thực hiện lại 5.43 với bốn nhánh A/B/C/D corrected.
4. Khóa mô hình, dự đoán và phân tích rồi tạo tập xác nhận tổng hợp mới ngoài 950xx đã quan sát. Chạy lại 5.44 FULL với cả FT/MP trên tuyến mới để có cặp đúng. Lưu 950xx như archive nghiên cứu và đối chứng hồi cứu.
5. 5.38 dùng policy 32D độc lập occupancy. Giữ các quỹ đạo, TripInfo và chỉ số giao thông của 5.38. Dùng bảng đã sửa nhãn trong legacy_538_relabelled/. 5.45 đã được tái phân nhóm occupancy trên quỹ đạo cũ sau khi xác minh trường legacy chưa chạm trần clip. Chạy lại quỹ đạo PPO 36D/40D nếu muốn kết luận về corrected. Điểm pressure, hành động MP và các chỉ số giao thông của lần chạy MP có thể bảo lưu.
6. Giữ log thời gian 5.46 cho phần triển khai legacy. Lặp benchmark với corrected policy và pipeline lấy feature đã sửa trước khi so sánh latency corrected. Giữ các lượt FT/MP nếu protocol và mục tiêu so sánh khớp, đo lại đối chứng khi điều kiện chạy thay đổi.

Có thể bảo lưu tuyến, mạng, lịch seed, nguồn movement, giao thức thống kê, các chỉ số độc lập occupancy trong baseline native và mọi artifact lịch sử với đúng mô tả phạm vi. Không dùng checkpoint cũ trong đánh giá corrected confirmatory. Pilot 5.47 là chẩn đoán frozen-weight. Dừng tại đây trước khi huấn luyện lại hàng loạt.
