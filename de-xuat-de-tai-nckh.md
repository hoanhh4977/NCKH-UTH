# Đề xuất đề tài NCKH cho sinh viên CNTT – Đại học GTVT TP.HCM (UTH)

## 1. Lưu ý về nguồn thông tin
Không tìm được danh sách đề tài NCKH sinh viên của UTH trên web công khai. Các kết quả tìm kiếm chủ yếu là của trường khác (UIT, HUTECH, HUIT) hoặc UTC (Hà Nội). Vì vậy phần đề xuất dưới đây dựa trên thế mạnh của UTH (giao thông, logistics, hàng hải, đô thị TP.HCM) và xu hướng chung, **chưa được đối chiếu với đề tài cũ của UTH**.

Thông tin kiểm chứng được:
- Sinh viên UTH đạt 18 giải tại Olympic Cơ học toàn quốc lần 35 (2025) – mảng cơ học, không phải CNTT. [moc.gov.vn](https://moc.gov.vn/vn/tin-tuc/1184/85262/sinh-vien-dai-hoc-gtvt-tp-hcm-xuat-sac-dat-nhieu-thanh-tich-cao-tai-ky-thi-olympic-co-hoc-toan-quoc-lan-thu-35-nam-2025.aspx)
- Euréka 2025 vinh danh 192 đề tài xuất sắc, nhiều đề tài về AI, chuyển đổi số, ứng dụng thực tiễn. [baovanhoa.vn](https://baovanhoa.vn/doi-song/192-de-tai-xuat-sac-duoc-vinh-danh-186509.html)
- Một thông báo của Viện Kinh tế và Phát triển GTVT (năm học 2021-2022, chưa xác nhận là UTH): nhóm không quá 5 sinh viên, đề tài nghiệm thu cấp Trường được cộng điểm rèn luyện và hỗ trợ kinh phí.

## 2. Cách đối chiếu đề tài cũ
1. Website [ut.edu.vn](https://ut.edu.vn), mục Khoa học công nghệ / Phòng KHCN: danh sách đề tài NCKH sinh viên đã nghiệm thu.
2. Hỏi khoa CNTT và giảng viên về đề tài các khóa trước.
3. Tạp chí Khoa học Công nghệ GTVT trên vjol.info.vn: xem hướng nghiên cứu của giảng viên.

## 3. Danh sách đề tài đề xuất

| # | Đề tài | Công nghệ | Dữ liệu | Độ khó |
|---|---|---|---|---|
| 1 | Đếm và phân loại phương tiện từ camera giao thông, ưu tiên xe máy ở TP.HCM | YOLO, OpenCV, tracking | Camera công khai, tự quay, dataset mở | Vừa |
| 2 | Nhận diện biển số / vi phạm (không đội mũ bảo hiểm, đi sai làn) bằng mô hình nhẹ trên thiết bị biên (Jetson, Raspberry Pi) | Deep learning, edge AI | Tự thu thập | Vừa |
| 3 | Ứng dụng di động gợi ý lộ trình kết hợp xe buýt, metro số 1, xe đạp công cộng ở TP.HCM | Flutter/React Native, GTFS API | GTFS, OpenStreetMap | Dễ – vừa |
| 4 | Dự đoán mật độ giao thông / thời gian di chuyển theo giờ và thời tiết | Machine learning, chuỗi thời gian | Google Maps API, dữ liệu mở | Vừa |
| 5 | Hệ thống quản lý bãi đỗ xe thông minh trong trường (camera + biển số, báo chỗ trống) | IoT, AI, web | Tự thu thập tại trường | Dễ – vừa |
| 6 | Chatbot RAG hỏi đáp quy chế, đào tạo, NCKH của UTH | LLM, RAG, vector DB | Tài liệu công khai của trường | Dễ |
| 7 | Tối ưu tuyến giao hàng / xếp container (VRP) bằng thuật toán di truyền hoặc heuristic | Metaheuristic, Python | Dữ liệu giả lập, benchmark | Khó hơn |

## 4. Gợi ý chọn đề tài
- Nên bắt đầu với **#1, #5 hoặc #6**: dữ liệu dễ có, làm được trong 6 tháng, có demo trực quan.
- **#1 và #2** gắn với giao thông, hợp thế mạnh của UTH.
- Cần một điểm mới rõ ràng (tối ưu cho xe máy, chạy trên thiết bị rẻ...). Đề tài chỉ lặp lại YOLO đếm xe thường khó đạt giải.
- Cần giảng viên hướng dẫn (thầy cô dạy AI, thị giác máy tính, hệ thống thông tin).
- Nhóm 3–5 người, phân vai: AI, backend/app, thu thập dữ liệu, viết báo cáo.

## 5. 100 đề tài mở rộng (#8 – #107)
Độ khó: **D** = dễ, **V** = vừa, **K** = khó. Đây là ý tưởng ban đầu, cần kiểm tra trùng lặp và tính mới trước khi đăng ký.

### A. Thị giác máy tính trong giao thông (#8–#22)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 8 | Phát hiện ổ gà, nứt mặt đường từ ảnh điện thoại/camera hành trình | YOLO, segmentation | V |
| 9 | Nhận diện biển báo giao thông Việt Nam theo thời gian thực | CNN, YOLO | V |
| 10 | Phát hiện người đi bộ băng qua đường sai quy định | Object detection, tracking | V |
| 11 | Phát hiện tài xế buồn ngủ, mất tập trung qua camera | MediaPipe, CNN | V |
| 12 | Phát hiện tai nạn/va chạm từ video camera giao thông | Video classification | K |
| 13 | Ước lượng tốc độ phương tiện từ một camera | Homography, tracking | V |
| 14 | Phát hiện xe đậu đỗ trái phép trước cổng trường, bệnh viện | Detection + vùng cấm | D |
| 15 | Phân tích mức độ ùn tắc từ ảnh camera (phân lớp thông thoáng/đông/kẹt) | CNN, transfer learning | D |
| 16 | Phát hiện ngập nước trên đường qua camera | Segmentation | V |
| 17 | Nhận diện xe buýt/metro và đếm hành khách lên xuống | Detection, tracking | V |
| 18 | Phát hiện chướng ngại vật trên đường ray, đường sắt | Detection | V |
| 19 | Nhận diện loại xe tải, container, đọc mã số container | Detection + OCR | V |
| 20 | Đọc biển số xe máy Việt Nam trong điều kiện ban đêm, mưa | OCR, image enhancement | V |
| 21 | Đếm xe ngược chiều, phát hiện đi ngược chiều | Tracking, hướng di chuyển | V |
| 22 | Nhận diện đèn tín hiệu giao thông và đếm ngược cho người khiếm thị | Detection, mobile AI | V |

### B. Dữ liệu và dự báo (#23–#34)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 23 | Dự báo nhu cầu hành khách xe buýt/metro theo giờ | LSTM, XGBoost | V |
| 24 | Phân tích và trực quan hóa dữ liệu tai nạn giao thông TP.HCM | Python, Power BI | D |
| 25 | Dự báo điểm đen tai nạn bằng học máy | Clustering, classification | V |
| 26 | Dự đoán thời gian đến của xe buýt (ETA) | Regression, GPS | V |
| 27 | Phân tích chất lượng không khí quanh các trục giao thông chính | Time series, IoT data | V |
| 28 | Dự báo giá cước/nhu cầu xe công nghệ theo khu vực | ML | V |
| 29 | Phân cụm hành vi di chuyển của sinh viên từ dữ liệu khảo sát | K-means, thống kê | D |
| 30 | Phát hiện bất thường trong dữ liệu GPS xe tải | Anomaly detection | V |
| 31 | Dự đoán thời gian chờ ở cổng cảng/kho bãi | ML, queueing | V |
| 32 | Phân tích cảm xúc đánh giá dịch vụ metro/xe buýt trên mạng xã hội | NLP, sentiment | D |
| 33 | Xây dựng data warehouse và dashboard cho dữ liệu giao thông mở | ETL, BI | V |
| 34 | Dự báo tiêu thụ nhiên liệu của xe theo lộ trình | Regression | V |

### C. Ứng dụng web/mobile giao thông và đô thị (#35–#46)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 35 | App báo cáo sự cố giao thông (ổ gà, ngập, hỏng đèn) có bản đồ | Mobile, GIS | D |
| 36 | App ghép xe đi chung (carpool) cho sinh viên UTH | Mobile, matching | V |
| 37 | Hệ thống đặt chỗ đỗ xe trước cho bãi đỗ trong khu vực | Web, mobile | V |
| 38 | App tra cứu thông tin tuyến buýt, trạm, giờ chạy TP.HCM | Mobile, GTFS | D |
| 39 | Bản đồ lộ trình an toàn cho xe đạp/người đi bộ | GIS, OSM | V |
| 40 | Web học luật giao thông bằng gamification | Web, game | D |
| 41 | App ghi nhận hành trình và tính lượng khí thải CO2 cá nhân | Mobile, GPS | V |
| 42 | Hệ thống quản lý đội xe cho doanh nghiệp vận tải nhỏ | Web, GPS | V |
| 43 | Nền tảng thuê xe đạp/xe máy điện trong khuôn viên trường | Mobile, QR | V |
| 44 | App cảnh báo ngập theo vị trí kết hợp cộng đồng báo cáo | Mobile, crowdsourcing | V |
| 45 | Hệ thống bán vé điện tử xe buýt bằng QR | Web, mobile, payment mock | V |
| 46 | App dẫn đường trong trường và tòa nhà (indoor navigation) | BLE/QR, mobile | V |

### D. IoT và hệ thống nhúng (#47–#58)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 47 | Đèn giao thông thích ứng theo mật độ xe (mô hình thu nhỏ) | ESP32, camera | V |
| 48 | Cảm biến chỗ đỗ xe bằng siêu âm/từ trường | ESP32, MQTT | D |
| 49 | Thiết bị cảnh báo va chạm cho xe đạp/xe máy | Cảm biến, BLE | V |
| 50 | Hệ thống giám sát hành trình xe giá rẻ bằng GPS + 4G | ESP32, GPS | V |
| 51 | Cảnh báo rượu bia/khói trong cabin xe | Cảm biến khí | D |
| 52 | Trạm đo chất lượng không khí bên đường, đẩy dữ liệu lên cloud | IoT, dashboard | D |
| 53 | Xe tự hành mô hình đi theo làn (lane following) | Raspberry Pi, CV | V |
| 54 | Hệ thống phát hiện ngập đường bằng cảm biến mực nước | IoT, LoRa | V |
| 55 | Hệ thống kiểm soát ra vào trường bằng thẻ/khuôn mặt | RFID, face recognition | V |
| 56 | Thiết bị đếm người trên xe buýt bằng cảm biến | IoT | D |
| 57 | Hệ thống giám sát nhiệt độ hàng lạnh trong vận chuyển | IoT, cloud | D |
| 58 | Giám sát rung động và hư hỏng cầu bằng cảm biến gia tốc (mô hình) | MEMS, ML | K |

### E. Logistics và tối ưu hóa (#59–#68)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 59 | Tối ưu tuyến giao hàng chặng cuối nội thành có khung giờ (VRPTW) | OR-Tools, GA | K |
| 60 | Phân bổ vị trí kho/điểm lấy hàng bằng thuật toán phân cụm | Clustering, GIS | V |
| 61 | Lập lịch xe buýt và tài xế | Tối ưu tổ hợp | K |
| 62 | Tối ưu sắp xếp hàng lên xe tải (bin packing 3D) | Heuristic | V |
| 63 | Tối ưu luồng xe vào cổng cảng bằng mô phỏng | SimPy, simulation | V |
| 64 | So sánh thuật toán tìm đường ngắn nhất trong điều kiện kẹt xe | A*, Dijkstra, dữ liệu thực | D |
| 65 | Gợi ý địa điểm đặt trạm sạc xe điện | Tối ưu, GIS | V |
| 66 | Mô phỏng giao thông một khu vực bằng SUMO và đánh giá phương án | SUMO | V |
| 67 | Hệ thống quản lý kho thông minh (WMS) có gợi ý vị trí lưu trữ | Web, tối ưu | V |
| 68 | Tối ưu chu kỳ đèn tín hiệu bằng học tăng cường | RL, SUMO | K |

### F. LLM, NLP và trợ lý thông minh (#69–#78)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 69 | Trợ lý ảo tra cứu luật giao thông và mức phạt (RAG) | LLM, RAG | V |
| 70 | Chatbot hỗ trợ tân sinh viên UTH (học phí, lịch, thủ tục) | LLM, RAG | D |
| 71 | Trợ lý hỏi đáp thông tin tuyến buýt/metro bằng giọng nói | ASR, LLM | V |
| 72 | Tóm tắt tự động văn bản pháp luật giao thông | NLP, LLM | V |
| 73 | Hệ thống chấm bài lập trình tự động có phản hồi bằng LLM | Sandbox, LLM | V |
| 74 | Phân loại phản ánh của người dân về giao thông (tiếng Việt) | PhoBERT | V |
| 75 | Sinh câu hỏi trắc nghiệm tự động từ giáo trình | LLM | D |
| 76 | Tìm kiếm ngữ nghĩa tài liệu và đề tài NCKH của trường | Embeddings, vector DB | D |
| 77 | Trích xuất thông tin từ chứng từ vận tải (vận đơn, hóa đơn) | OCR, LLM | V |
| 78 | Dịch và hỗ trợ thuật ngữ chuyên ngành giao thông Anh–Việt | NLP | V |

### G. An toàn thông tin và blockchain (#79–#86)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 79 | Truy xuất nguồn gốc hàng hóa trong chuỗi vận chuyển bằng blockchain | Blockchain, smart contract | V |
| 80 | Phát hiện xâm nhập mạng cho hệ thống IoT giao thông | ML, IDS | V |
| 81 | Bảo mật dữ liệu vị trí người dùng ứng dụng giao thông | Privacy, mã hóa | V |
| 82 | Phát hiện lừa đảo/phishing nhắm vào sinh viên | NLP, ML | D |
| 83 | Hệ thống xác thực điểm danh chống gian lận (QR động + định vị) | Web, mobile | D |
| 84 | Đánh giá lỗ hổng bảo mật của một số ứng dụng giao thông phổ biến | Pentest cơ bản | V |
| 85 | Phát hiện deepfake khuôn mặt trong hệ thống điểm danh | Deep learning | K |
| 86 | Ký số và lưu vết chứng chỉ, bảng điểm bằng blockchain | Blockchain | V |

### H. Giáo dục và đời sống sinh viên (#87–#94)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 87 | Hệ thống gợi ý môn học và lộ trình học theo năng lực | Recommender | V |
| 88 | Dự đoán nguy cơ rớt môn/bỏ học từ dữ liệu học tập | ML | V |
| 89 | Hệ thống điểm danh bằng nhận diện khuôn mặt trong lớp học | Face recognition | V |
| 90 | Nền tảng kết nối nhóm học tập và gia sư sinh viên | Web, matching | D |
| 91 | App quản lý thời gian và deadline tích hợp lịch trường | Mobile | D |
| 92 | Hệ thống tìm đồ thất lạc trong trường bằng ảnh | Image retrieval | D |
| 93 | Phân tích khảo sát hài lòng sinh viên bằng NLP | NLP | D |
| 94 | Tối ưu xếp thời khóa biểu và phòng học | Tối ưu, GA | K |

### I. Hàng hải, đường sắt, hàng không, cảng (#95–#102)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 95 | Theo dõi tàu thuyền bằng dữ liệu AIS và phát hiện hành vi bất thường | Data analysis | V |
| 96 | Dự báo thời gian tàu cập cảng | ML | V |
| 97 | Phát hiện lỗi/khuyết tật bề mặt container, thân tàu từ ảnh | CV | V |
| 98 | Giám sát an toàn tại cảng/công trường bằng AI (mũ, áo phản quang) | Detection | D |
| 99 | Mô phỏng vận hành tuyến metro và đánh giá giãn cách đoàn tàu | Simulation | K |
| 100 | Hệ thống quản lý bảo trì phương tiện/thiết bị dự đoán hỏng hóc | Predictive maintenance | V |
| 101 | Số hóa và quản lý hồ sơ tàu, thuyền viên | Web, DB | D |
| 102 | Bản sao số (digital twin) đơn giản của một nút giao thông | Unity/SUMO | K |

### J. Game, AR/VR và mô phỏng (#103–#107)
| # | Đề tài | Công nghệ | Độ khó |
|---|---|---|---|
| 103 | Game mô phỏng lái xe để dạy luật giao thông cho học sinh | Unity | V |
| 104 | AR hướng dẫn quy trình bảo dưỡng phương tiện | ARCore/Unity | V |
| 105 | VR tham quan ảo cảng, nhà ga, tuyến metro | Unity, VR | V |
| 106 | Mô phỏng sơ tán khẩn cấp tại nhà ga/tòa nhà | Agent-based | K |
| 107 | Game giáo dục an toàn giao thông cho trẻ em | Unity/Godot | D |

## 6. Top 20 đề tài phù hợp với bạn
Tiêu chí lọc (theo câu trả lời của bạn): mạnh AI/ML và dữ liệu/thuật toán; mục tiêu đạt giải (Euréka, cấp trường); độ khó trộn lẫn; có GPU/Colab. Đề tài cần IoT/phần cứng đã được loại.

Xếp theo thứ tự ưu tiên. **Điểm nhấn** là hướng tạo tính mới để thuyết phục hội đồng; đây là gợi ý của tôi, cần kiểm tra lại tài liệu trước khi chốt.

| Hạng | # | Đề tài | Khó | Điểm nhấn để đạt giải |
|---|---|---|---|---|
| 1 | 16 | Phát hiện ngập nước trên đường qua camera | V | Vấn đề rất thời sự ở TP.HCM, ít người làm; có thể ước lượng mức ngập |
| 2 | 1 | Đếm và phân loại phương tiện, ưu tiên xe máy | V | Dataset xe máy VN tự gán nhãn, so sánh nhiều mô hình |
| 3 | 8 | Phát hiện ổ gà, nứt mặt đường | V | Kết hợp GPS để lập bản đồ hư hỏng đường |
| 4 | 20 | Đọc biển số xe máy trong điều kiện ban đêm, mưa | V | Làm rõ bài toán khó (biển 2 dòng, mờ) và đo hiệu quả cải thiện |
| 5 | 25 | Dự báo điểm đen tai nạn bằng học máy | V | Dữ liệu thật + bản đồ nhiệt, ý nghĩa chính sách |
| 6 | 69 | Trợ lý luật giao thông và mức phạt (RAG) | V | Có demo ấn tượng, đánh giá độ chính xác trên bộ câu hỏi tự xây |
| 7 | 13 | Ước lượng tốc độ phương tiện từ một camera | V | Có thể kiểm chứng bằng GPS thực tế |
| 8 | 68 | Tối ưu chu kỳ đèn tín hiệu bằng học tăng cường (SUMO) | K | Tính mới cao, so sánh với đèn chu kỳ cố định |
| 9 | 4 | Dự đoán mật độ giao thông theo giờ và thời tiết | V | Kết hợp dữ liệu thời tiết, so sánh LSTM và XGBoost |
| 10 | 11 | Phát hiện tài xế buồn ngủ, mất tập trung | V | Chạy nhẹ, thời gian thực; đánh giá trên dữ liệu có đeo kính, ban đêm |
| 11 | 9 | Nhận diện biển báo giao thông Việt Nam | V | Dataset biển báo VN, so sánh mô hình nhẹ |
| 12 | 59 | Tối ưu tuyến giao hàng nội thành có khung giờ (VRPTW) | K | Dữ liệu thực TP.HCM, so sánh GA với OR-Tools |
| 13 | 26 | Dự đoán thời gian đến của xe buýt (ETA) | V | Dữ liệu GPS thực, ứng dụng trực tiếp |
| 14 | 12 | Phát hiện tai nạn từ video camera giao thông | K | Bài toán khó, ít dữ liệu; cần nhiều thời gian |
| 15 | 74 | Phân loại phản ánh người dân về giao thông (PhoBERT) | V | Dữ liệu tiếng Việt tự thu thập, đóng góp dataset |
| 16 | 88 | Dự đoán nguy cơ rớt môn từ dữ liệu học tập | V | Cần dữ liệu thật của trường, có thể gặp rào cản quyền riêng tư |
| 17 | 15 | Phân loại mức ùn tắc từ ảnh camera | D | Nhanh, dễ làm; nên nâng cấp thành dự báo ùn tắc ngắn hạn |
| 18 | 24 | Phân tích và trực quan hóa dữ liệu tai nạn giao thông TP.HCM | D | Dashboard đẹp, ít rủi ro; khó đạt giải cao nếu chỉ mô tả |
| 19 | 6 | Chatbot RAG hỏi đáp thông tin trường UTH | D | Dễ làm, dùng thật được; cần điểm mới (đa nguồn, trích dẫn nguồn) |
| 20 | 64 | So sánh thuật toán tìm đường trong điều kiện kẹt xe | D | Nhẹ, thiên về thực nghiệm; phù hợp làm đề tài phụ |

### Bộ ba nên cân nhắc đầu tiên
- **An toàn, ít rủi ro:** #1 (đếm xe máy) hoặc #16 (ngập nước).
- **Cân bằng:** #8 hoặc #25.
- **Tham vọng, tính mới cao:** #68 (học tăng cường đèn tín hiệu).

Lưu ý: chưa kiểm tra mức độ trùng lặp với đề tài cũ của UTH. Cần làm bước này trước khi chọn.

## 7. Xếp hạng lại theo tiêu chí mới: khả năng triển khai và giải quyết vấn đề thực tế
Điểm 1–5 là **đánh giá chủ quan của tôi**, chưa kiểm chứng. Cần xác nhận lại bằng khảo sát, phỏng vấn hoặc số liệu thật trước khi đưa vào đề cương.

- **Thực tế:** vấn đề có thật và đủ lớn ở TP.HCM / UTH không.
- **Triển khai:** có thể chạy thử (pilot) ngoài đời với dữ liệu, thiết bị, quyền truy cập sẵn có không.
- **Điểm nhấn:** tính mới để đạt giải (từ mục 6).

| Hạng | # | Đề tài (có điều chỉnh) | Thực tế | Triển khai | Điểm nhấn | Cách triển khai thử |
|---|---|---|---|---|---|---|
| 1 | 8 + 35 | Phát hiện ổ gà/nứt đường từ điện thoại gắn xe máy, tự gắn tọa độ GPS và đẩy lên bản đồ | 5 | 5 | 4 | Chỉ cần điện thoại, không cần hạ tầng; đi thu dữ liệu quanh trường và các tuyến quen thuộc |
| 2 | 16 + 44 | Cảnh báo ngập bằng ảnh cộng đồng gửi lên, AI phân loại và ước lượng mức ngập, hiển thị bản đồ | 5 | 4 | 5 | Dùng ảnh người dùng gửi thay vì phụ thuộc camera của thành phố; thử trong mùa mưa |
| 3 | 69 | Trợ lý hỏi đáp luật giao thông và mức phạt (RAG), luôn trích dẫn điều khoản | 4 | 5 | 3 | Dữ liệu là văn bản pháp luật công khai; triển khai dạng web/Zalo/Telegram; đo độ chính xác trên bộ câu hỏi tự xây |
| 4 | 6 + 70 | Chatbot hỏi đáp thông tin UTH cho tân sinh viên, có trích dẫn nguồn | 4 | 5 | 2 | Có thể chạy thật cho sinh viên trường (cần phép của nhà trường); đo số câu trả lời đúng và mức hài lòng |
| 5 | 1 | Đếm và phân loại phương tiện, ưu tiên xe máy, có thống kê theo giờ | 4 | 4 | 3 | Tự quay video tại một nút giao gần trường; xuất báo cáo lưu lượng theo giờ |
| 6 | 11 | Cảnh báo tài xế buồn ngủ trên điện thoại | 4 | 4 | 3 | Chạy trên điện thoại, không cần phần cứng; chú ý an toàn khi thử nghiệm |
| 7 | 59 | Tối ưu tuyến giao hàng nội thành cho doanh nghiệp nhỏ | 4 | 3 | 4 | Cần dữ liệu thật từ một cửa hàng/đơn vị giao hàng; nếu có thì rất thuyết phục |
| 8 | 26 | Dự đoán thời gian đến của xe buýt | 4 | 3 | 3 | Phụ thuộc nguồn dữ liệu GPS xe buýt; cần kiểm tra dữ liệu có truy cập được không |
| 9 | 25 | Dự báo điểm đen tai nạn | 4 | 2 | 4 | Dữ liệu tai nạn chi tiết khó xin; cần thư/giảng viên giới thiệu |
| 10 | 68 | Học tăng cường cho đèn tín hiệu (SUMO) | 4 | 1 | 5 | Chỉ dừng ở mô phỏng, không triển khai ngoài đời được; hợp làm hướng bài báo hơn là sản phẩm |

### Thay đổi so với top 20 ở mục 6
- **#8 lên đầu**, vì chỉ cần điện thoại, ra đường thử được ngay và vấn đề ai cũng thấy.
- **#16 được ghép với #44**: không phụ thuộc quyền truy cập camera của thành phố, vì dùng ảnh cộng đồng.
- **#68 và #25 tụt hạng**: một đề tài chỉ dừng ở mô phỏng, đề tài kia khó có dữ liệu.
- **#69 và #6/#70 lên**: triển khai thật được ngay, nhưng điểm nhấn thấp hơn, nên cần thêm điểm mới (ví dụ đánh giá nghiêm ngặt độ chính xác, giảm "bịa" thông tin).

### Cách chứng minh "giải quyết vấn đề thực tế" trong đề tài
1. Mở đầu bằng **bằng chứng hiện trạng**: số liệu chính thức, bài báo, ảnh chụp thực tế hoặc khảo sát 50–100 người.
2. Nêu rõ **ai dùng** (người đi xe máy, sinh viên, đơn vị quản lý đường...) và họ đang xử lý vấn đề bằng cách nào hiện nay.
3. **Chạy thử ngoài đời** ở quy mô nhỏ (một tuyến đường, một học kỳ, một nhóm người dùng) và đo kết quả bằng số.
4. Nêu giới hạn: điều kiện thời tiết, thiết bị, quyền riêng tư (ảnh có biển số, khuôn mặt).

## 8. Top 10 đề tài vừa thực tế vừa mới
Mỗi đề tài đã được **làm nhọn lại** để có điểm mới cụ thể, nên không hoàn toàn trùng với tên ở các mục trước. Điểm 1–5 là đánh giá chủ quan của tôi. **Chưa kiểm tra tính mới bằng tài liệu**: trước khi chốt, cần tìm trên Google Scholar, Euréka các năm trước và kho đề tài của UTH để chắc chưa ai làm.

| Hạng | Đề tài (bản làm nhọn) | Thực tế | Mới | Khả thi | Tổng |
|---|---|---|---|---|---|
| 1 | **Ước lượng độ sâu ngập từ ảnh cộng đồng** bằng vật tham chiếu (bánh xe máy, người, lề đường), hiển thị bản đồ ngập theo thời gian thực (#16+#44) | 5 | 5 | 4 | 14 |
| 2 | **Phát hiện và xếp hạng mức độ nguy hiểm của ổ gà đối với xe máy**, kết hợp camera và cảm biến gia tốc điện thoại, gắn GPS (#8+#35) | 5 | 4 | 5 | 14 |
| 3 | **Chỉ số an toàn tuyến đường đi học**: tổng hợp ổ gà, ngập, mật độ xe, tai nạn thành điểm cho từng tuyến quanh UTH (kết hợp #8, #16, #24) | 4 | 5 | 4 | 13 |
| 4 | **Phát hiện lấn chiếm vỉa hè** (xe đậu, hàng quán) từ ảnh/video, thống kê theo tuyến và khung giờ (mở rộng #14) | 5 | 4 | 4 | 13 |
| 5 | **Trợ lý luật giao thông theo tình huống**: người dùng mô tả sự việc, hệ thống trả điều khoản, mức phạt, có trích dẫn và từ chối khi không chắc (#69) | 4 | 4 | 5 | 13 |
| 6 | **Dự báo ùn tắc ngắn hạn (15–30 phút) tại một nút giao** từ video, dùng camera giá rẻ (#1+#15) | 4 | 4 | 4 | 12 |
| 7 | **Tối ưu tuyến giao hàng cho cửa hàng nhỏ** có ràng buộc đặc thù TP.HCM: hẻm, xe máy, giờ cấm tải (#59) | 4 | 4 | 3 | 11 |
| 8 | **Đánh giá chất lượng vỉa hè/lối đi bộ** từ ảnh (mức độ liên tục, vật cản, độ dốc) cho người khiếm thị/xe lăn (ý tưởng mới) | 4 | 5 | 3 | 12 |
| 9 | **Dự đoán thời gian đến xe buýt bằng GPS cộng đồng** từ sinh viên đi buýt đến trường (#26) | 4 | 4 | 3 | 11 |
| 10 | **Phân loại và định tuyến phản ánh của người dân** về giao thông/đô thị bằng PhoBERT, kèm bộ dữ liệu tiếng Việt tự xây (#74) | 4 | 4 | 4 | 12 |

### Gợi ý chọn
- **Làm một mình hoặc nhóm nhỏ, ít rủi ro:** #2 hoặc #5.
- **Điểm mới và thực tế cao nhất:** #1 (ngập) và #2 (ổ gà). Nếu có thể, ghép thành nền tảng chung "bản đồ hạ tầng đô thị từ cộng đồng", sau đó mở rộng sang #3.
- **Muốn bài báo khoa học:** #8 hoặc #10, vì đóng góp bộ dữ liệu mới.
- **Rủi ro cần xử lý sớm:** quyền riêng tư (ảnh có khuôn mặt, biển số), quyền truy cập dữ liệu, và việc người dùng chịu gửi ảnh/GPS.

### Việc cần làm trước khi chốt
1. Tìm tài liệu liên quan cho 3 đề tài ưu tiên (Google Scholar, từ khóa tiếng Anh và tiếng Việt) để xác nhận điểm mới.
2. Kiểm tra dữ liệu có thu thập được không: thử thu 100–200 mẫu trong 1 tuần.
3. Hỏi giảng viên về đề tài cũ của UTH và khả năng hướng dẫn.

## 9. Xếp hạng theo dataset và phương pháp hiện có (giao thông + đại học)
Khả thi ở đây chỉ dựa trên hai yếu tố: **dataset đã có** cho bài toán và **phương pháp đã được kiểm chứng**. Điểm 1–5 là đánh giá chủ quan của tôi, dựa trên các nguồn đã tra cứu bên dưới. Nguồn nào chưa tra cứu được tôi ghi rõ là **chưa kiểm chứng**.

### 9.1. Dataset đã tra cứu
| Bài toán | Dataset | Nội dung | Khoảng trống cần tự thu |
|---|---|---|---|
| Ổ gà, nứt đường | [RDD2022](https://arxiv.org/abs/2209.08538) | 47.420 ảnh, hơn 55.000 hư hỏng (nứt dọc, nứt ngang, nứt mai rùa, ổ gà); gồm 6 nước, **không có Việt Nam** | Ảnh đường Việt Nam từ điện thoại gắn xe máy để tinh chỉnh |
| Phương tiện, xe máy dày đặc | [Bộ ảnh CCTV Đà Nẵng](https://www.techscience.com/cmc/v88n1/67301) (CMC 2026) | 23.364 ảnh, hơn 1,1 triệu đối tượng (người, xe đạp, xe máy, ô tô, xe buýt, xe tải, đèn tín hiệu), giấy phép CC BY 4.0; YOLOv11m tinh chỉnh nâng mAP từ 0,409 lên 0,788 | Video tại TP.HCM để kiểm tra khả năng tổng quát hóa và làm dự báo ùn tắc theo thời gian |
| Độ sâu ngập từ ảnh | DeepFlood (8.145 ảnh, sai số khoảng 11 cm); [bộ ảnh xe ngập nước](https://meetingorganizer.copernicus.org/EGU25/EGU25-4320.html) (3.367 ảnh, 5 mức ngập); [FloodIMG](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10164831/) (hơn 9.200 ảnh, thiên về phân đoạn); [FloodNet](https://arxiv.org/abs/2012.02951) (ảnh trên không, không đo độ sâu) | Không có dữ liệu Việt Nam, không dùng xe máy làm vật tham chiếu |
| Luật, hỏi đáp pháp lý | [VLQA](https://arxiv.org/abs/2507.19995): hơn 3.000 câu hỏi thật của công dân, liên kết với khoảng 59.000 điều khoản; cuộc thi ALQAC (2021–2025) | Phải trích tập con về giao thông và tự xây bộ câu hỏi kiểm thử |
| Phản hồi sinh viên | [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback): hơn 16.000 câu, nhãn cảm xúc và chủ đề (giảng viên, chương trình đào tạo, cơ sở vật chất, khác); PhoBERT đạt kết quả tốt nhất đã công bố; **giấy phép ghi "unknown"** | Phản hồi riêng của UTH để kiểm tra chuyển miền |
| Dự đoán bỏ học/rớt môn | [OULAD](https://archive.ics.uci.edu/dataset/349): 32.593 sinh viên, 22 lớp, CC BY 4.0; mô hình GBM đạt AUC tới khoảng 0,91 | Dữ liệu của trường Việt Nam (khó xin, có vấn đề quyền riêng tư) |

Chưa tra cứu: dataset cho vỉa hè/lấn chiếm, GPS xe buýt, biển số xe máy Việt Nam, bài toán xếp thời khóa biểu (benchmark như ITC-2007 chỉ là hiểu biết của tôi, **chưa kiểm chứng**).

### 9.2. Top 10 theo mức khả thi và tính thực tế
Khả thi = Dataset + Phương pháp (tối đa 10). Tổng = Thực tế + Khả thi + Mới (tối đa 20).

| Hạng | Đề tài | Lĩnh vực | Thực tế | Dataset | Phương pháp | Mới | Tổng |
|---|---|---|---|---|---|---|---|
| 1 | **Phát hiện ổ gà/nứt đường cho xe máy**: tinh chỉnh từ RDD2022, ảnh Việt Nam tự thu, xếp hạng nguy hiểm (#8) | Giao thông | 5 | 4 | 5 | 4 | 18 |
| 2 | **Đếm xe máy và dự báo ùn tắc ngắn hạn**: tinh chỉnh từ bộ CCTV Đà Nẵng, tracking (#1+#15) | Giao thông | 4 | 5 | 5 | 3 | 17 |
| 3 | **Phân tích phản hồi sinh viên UTH**: huấn luyện trên UIT-VSFC, chuyển miền sang dữ liệu UTH, tóm tắt thành hành động đề xuất cho khoa/phòng ban (#93) | Đại học | 4 | 5 | 5 | 3 | 17 |
| 4 | **Trợ lý luật giao thông theo tình huống (RAG)**: dùng tập con của VLQA, tự xây bộ câu hỏi kiểm thử (#69) | Giao thông | 4 | 4 | 5 | 3 | 16 |
| 5 | **Ước lượng độ sâu ngập có xe máy làm vật tham chiếu**: tinh chỉnh từ các bộ ảnh ngập (#16+#44) | Giao thông | 5 | 2 | 3 | 5 | 15 |
| 6 | **Dự đoán nguy cơ rớt môn/bỏ học**: phương pháp từ OULAD, áp dụng cho dữ liệu UTH nếu được cấp (#88) | Đại học | 4 | 3 | 5 | 3 | 15 |
| 7 | **Phát hiện lấn chiếm vỉa hè** (chưa tra cứu dataset) (#14 mở rộng) | Giao thông | 5 | 2 | 4 | 4 | 15 |
| 8 | **Chatbot hỏi đáp thông tin UTH (RAG)**: dữ liệu từ quy chế, thông báo công khai (#6+#70) | Đại học | 4 | 3 | 5 | 2 | 14 |
| 9 | **Xếp thời khóa biểu/phòng học** bằng tối ưu hóa (chưa kiểm chứng benchmark) (#94) | Đại học | 4 | 3 | 4 | 3 | 14 |
| 10 | **Dự đoán thời gian đến xe buýt** (chưa tra cứu dataset) (#26) | Giao thông | 4 | 2 | 4 | 3 | 13 |

### 9.3. Nhận xét
- **#1 và #2 an toàn nhất** về dữ liệu và phương pháp: đã có dataset tiền huấn luyện, chỉ cần thêm dữ liệu địa phương. Đóng góp chính là bộ dữ liệu Việt Nam và đánh giá trên thực tế TP.HCM.
- **#3 là đề tài đại học khả thi nhất** về dataset và phương pháp. Vì bài toán phân loại cảm xúc đã có nhiều công bố, điểm mới phải nằm ở chuyển miền sang UTH và bước chuyển phản hồi thành đề xuất hành động.
- **#5 (ngập)** có điểm mới cao nhưng dataset yếu và dữ liệu thu thập phụ thuộc mùa mưa. Hôm nay (đầu tháng 12) đã gần hết mùa mưa thường kéo dài tới khoảng tháng 11, nên có thể phải dựa vào ảnh có sẵn trên mạng và tin tức, hoặc chờ mùa mưa sau.
- **#6 và #8** phụ thuộc việc nhà trường có cấp dữ liệu hay không. Cần hỏi giảng viên sớm trước khi chọn.
- **Cần lưu ý giấy phép:** UIT-VSFC ghi giấy phép "unknown", cần kiểm tra điều khoản trước khi dùng; bộ CCTV Đà Nẵng và OULAD là CC BY 4.0 nên phải ghi nguồn.

## 10. Bước tiếp theo
- [ ] Chọn 2–3 đề tài quan tâm nhất.
- [ ] Đối chiếu với danh sách đề tài cũ của trường để tránh trùng.
- [ ] Liên hệ giảng viên hướng dẫn.
- [ ] Viết đề cương: mục tiêu, phương pháp, kế hoạch 6 tháng, tính mới.
- [ ] Đăng ký theo thông báo của Phòng KHCN.
