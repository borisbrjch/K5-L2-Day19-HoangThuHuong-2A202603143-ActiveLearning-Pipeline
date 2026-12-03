# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (COCO), giữ nguyên cho baseline và mọi vòng train.
- **Số ảnh test và số box theo từng lớp**: 30 ảnh, 100 box — `car` 79, `truck` 10, `pedestrian` 11. Bộ test lấy từ ba recording R04, R05, R06.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: dùng `python3 tools/al.py init --seed 42` và giữ nguyên danh sách gợi ý. 20 ảnh trải trên 7 recording (R01, R02, R03, R07, R08, R09, R10; 2–3 ảnh mỗi đoạn), khoảng cách nhỏ nhất giữa hai ảnh cùng recording là 3.25 giây. Mục đích là tập train đầu có nhiều bối cảnh và điều kiện ánh sáng khác nhau, thay vì dồn vào một đoạn đường.
- **Quy ước tôi tự thêm khi gán nhãn**:
  - Xe buýt bỏ hẳn, không đổi thành `truck` (d19_039, duyệt 0 box).
  - Xe ở xa dưới ngưỡng 16 px, hoặc ảnh ngược sáng/lóa mạnh không nhận rõ lớp: duyệt 0 box (d19_155, d19_195, d19_278).
  - Pickup thùng thấp hoặc có giá nóc xếp `car`; pickup lắp thùng dụng cụ cao hoặc thân kín xếp `truck` (d19_030, d19_051, d19_167, d19_228).
  - Box chỉ ôm phần nhìn thấy; bỏ box trên phản chiếu, biển báo và rơ-moóc.

## 2. Kết quả từng phase

Bảng lấy từ `results/summary.md` do `python3 tools/al.py summary` tạo.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.677 | 0.776 | 0.760 | 0.768 | 0.839 | 0.398 | 0.794 |
| round0 | 20 | 0.615 | 0.835 | 0.760 | 0.796 | 0.858 | 0.248 | 0.740 |
| round1 | 35 | 0.627 | 0.798 | 0.790 | 0.794 | 0.885 | 0.234 | 0.763 |
| round2 | 50 | 0.632 | 0.788 | 0.780 | 0.784 | 0.860 | 0.312 | 0.724 |

AP50 đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0.50. mAP50 là trung bình AP50 của các lớp có nhãn trong bộ test. Các vòng đều dùng cùng `yolo26n.pt`, cùng bộ test 30 ảnh và cấu hình train 50 epoch, ảnh 640, `freeze=23`.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 25 / 26 / 6 / 7 / 14 | d19_030, d19_051, d19_167, d19_228, d19_286: model phân vân `car`/`truck` ở xe có thùng dụng cụ hoặc giá cao, hình dạng không giống mẫu quen và thường nằm xa. d19_177, d19_192: dãy xe đỗ chồng lấn, bị che và nhiễu nên box lệch; một box thừa trên xe phía xa bị xóa. |
| round2 | 15 / 15 | 34 / 7 / 0 / 9 / 2 | d19_207: bỏ sót một `car` do hai xe đỗ sát và chồng lấn; một box bị cột điện che nên cần chỉnh kích thước. d19_008 và d19_032: bỏ sót pedestrian do vị trí/hình dáng đặc biệt, trong đó người mặc áo đen khó nhận diện. d19_017: bỏ sót van chở hàng, cần gán `truck`. d19_173: pre-label tạo cả `car` và `truck` cho một pickup; giữ `truck` vì thùng hàng cao hơn cabin. d19_211: các xe quá xa và dưới ngưỡng 16 px được bỏ, còn hai object đủ kích thước được giữ đúng class. |

Round1 có 71 box pre-label và 64 box sau khi duyệt (`car` 51, `truck` 10, `pedestrian` 3). Round2 có 43 box pre-label và 50 box sau khi duyệt (`car` 41, `truck` 4, `pedestrian` 5). Hai ảnh `d19_048` và `d19_061` ở round2 được kiểm tra và duyệt với 0 box.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: mAP50 giảm từ 0.677 ở baseline xuống 0.615 ở round0, sau đó tăng lên 0.627 ở round1 và 0.632 ở round2. Round2 là kết quả tốt nhất trong ba vòng train nhưng vẫn thấp hơn baseline 0.677. Precision giảm nhẹ từ 0.798 ở round1 xuống 0.788 ở round2; recall giảm từ 0.790 xuống 0.780.
- **Theo lớp**: `car` cải thiện so với baseline ở round1 nhưng giảm ở round2 (0.839 → 0.858 → 0.885 → 0.860). `truck` là lớp kém nhất nhưng cải thiện rõ ở round2 (0.398 → 0.248 → 0.234 → 0.312); recall của truck cũng tăng từ 0.30 ở round1 lên 0.40 ở round2. `pedestrian` giảm dần sau baseline (0.794 → 0.740 → 0.763 → 0.724), với recall round2 là 0.545. Kết quả cho thấy thêm dữ liệu bất định đã giúp model nhận diện truck tốt hơn, nhưng chưa giải quyết được hoàn toàn sự mất cân bằng giữa các lớp. `car` chiếm 79/100 box test, trong khi `truck` chỉ có 10 và `pedestrian` 11, nên AP50 của hai lớp ít mẫu dao động mạnh.
- **Lỗi theo ID ảnh của round2**:
  - **Bỏ sót/sai lớp (FN)**: d19_024 có ba box `truck` nhỏ bị dự đoán thành `car` với confidence lần lượt khoảng 0.60–0.74; đồng thời một box `car` bị dự đoán thành `truck` với confidence 0.775. Các box có IoU cao với ground truth nhưng sai class, nên đây chủ yếu là lỗi phân biệt `car`/`truck`, không phải lỗi định vị. Giả thuyết là các xe nhỏ trong cùng một hàng có hình dạng tương tự và model dựa nhiều vào kích thước/ngoại hình hơn là loại thùng xe.
  - **Nhận nhầm (FP)**: d19_267 không có box trong nhãn test nhưng model vẫn dự đoán `truck` với confidence 0.639 ở vùng bên phải ảnh. Đây là vùng các thùng rác/thùng tối bên lề đường; giả thuyết là các vật tối, xếp thành cụm và có hình khối chữ nhật làm model liên tưởng đến thùng xe tải.
  - **Nhận nhầm thêm**: d19_253 có dự đoán `pedestrian` confidence 0.628 trên người đang đi xe đạp. Theo guideline, người đang đạp xe không được gán `pedestrian`; đây là lỗi phân biệt tư thế và ngữ cảnh, không chỉ là lỗi confidence thấp.
- **Ảnh model chọn so với ảnh tôi tự chọn ở vòng 0**: vòng 0 trải 20 ảnh trên 7 recording, ưu tiên độ phủ bối cảnh. Vòng 1 chọn 15 ảnh tập trung vào các cảnh đông xe, che khuất và ngược sáng; vòng 2 chọn tiếp 15 ảnh với nhiều trường hợp xe xa, pedestrian khó thấy và class `car`/`truck` không rõ. Cách chọn của model có tính mục tiêu cao hơn, nhưng kém đa dạng recording hơn cách chọn seed. Trong round2, các ghi chú cho thấy model thường bỏ sót object chứ không chỉ đặt box sai kích thước.
- **Nhận xét về active learning**: uncertainty sampling đã đưa các ảnh có lỗi thực tế vào vòng gán nhãn. Ở round2, người gán thêm 9 box và xóa 2 box; nhiều ghi chú mô tả object bị bỏ sót do che khuất, người mặc áo tối hoặc xe ở xa. Việc AP50 `truck` tăng từ 0.234 lên 0.312 là dấu hiệu tích cực sau khi bổ sung các mẫu khó. Tuy nhiên, `pedestrian` giảm còn 0.724 và một số lỗi tự tin vẫn tồn tại. Ví dụ d19_058 bị che/nhiễu nhưng có uncertainty thấp 0.268, xếp hạng 166/223, nên không được chọn; vì vậy uncertainty không thể thay thế việc rà soát đa dạng và kiểm tra âm tính.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba recording R04, R05, R06, cùng camera và tuyến đường, nên kết quả phản ánh một điều kiện ánh sáng và bối cảnh hẹp. Các frame trong cùng recording gần nhau về thời gian nên không độc lập hoàn toàn. Với `truck` chỉ có 10 box test và `pedestrian` 11 box, một vài box đổi kết quả là AP50 thay đổi đáng kể; vì vậy không nên suy rộng kết quả sang điều kiện giao thông khác.
- Tôi dừng sau round2 vì đã hoàn thành hai vòng active learning bắt buộc và đã có kết quả so sánh trên cùng bộ test. Notebook đã sinh `selections/round3.txt` và `prelabels/round3.xml`, nhưng tôi không train round3 vì thời gian còn lại không đủ để gán nhãn và phân tích thêm một vòng một cách đáng tin cậy. Nếu có thêm hai giờ, tôi sẽ hoàn thành round3, ưu tiên các ảnh có truck/pedestrian và kiểm tra riêng lỗi sai class `car`/`truck`.
