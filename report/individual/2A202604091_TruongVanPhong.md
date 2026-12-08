# Báo cáo Day 22 · Nhánh AV · Trương Văn Phong · 2A202604091

Môi trường: Python 3.13.7, numpy 2.5.5, máy Intel64 Family 6 Model 154 Stepping 3 (GenuineIntel, CPU offline). Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability`, `python verify.py --rerun`.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2706 |
| hard | 0 | 4 | 20 | 126 | 211 | 4348 |

Nhận xét (vì sao precision thấp dù recall cao):

- Với **FN**, giai đoạn gây nhiều lỗi nhất là `box_or_merge` (40/42 FN ở `easy` = 95,2%; 126/150 FN ở `hard` = 84,0%), kế đến là `size_filter` ở mức `hard` (20/150 FN = 13,3%) khi cảnh đông và nhiễu hơn làm cụm bị cắt nhỏ hoặc gộp lẫn với vật bên cạnh khiến tâm lệch quá ngưỡng `max_dist = 2.0` m. Giai đoạn `ground` không làm mất vật nào (`0` FN ở cả hai mức).
- Với **FP**, loại lỗi áp đảo là `clutter` (2706/2811 FP ở `easy` = 96,3%; 4348/4559 FP ở `hard` = 95,4%), phần còn lại là `near_object` (105 ở `easy`, 211 ở `hard`) do một xe bị tách thành nhiều mảnh.
- **Lý do precision thấp (~0,07) dù recall cao (0,8333 ở `easy`, 0,7059 ở `hard`):** pipeline LiDAR cổ điển chỉ gom cụm theo khoảng cách hình học và lọc theo ngưỡng kích thước hình hộp (`len` 0,3–12 m, `wid` <= 3,2 m, `hgt` 0,8–3,8 m), hoàn toàn không có bước phân loại ngữ nghĩa. Mọi vật thể tĩnh không có nhãn như cột đèn, cây, tường, hàng rào có kích thước lọt qua bộ lọc đều trở thành `FP clutter` (trung bình ~90–145 FP/khung), kéo precision xuống thấp dù phần lớn xe thật đều được giữ lại.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Dẫn các dòng tiêu biểu từ `results.json["sweep"]["mean_over_seeds"]` (trung bình trên seed 0–4):

| Mức | Thuật toán | `cluster_dist` (m) | `ground_dist` (m) | P | R | mean IoU | ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|
| easy | grid | 0.2 | 0.15 | 0.0462 | 0.8748 | 0.4130 | 66.36 |
| easy | grid | 0.3 | 0.08 | 0.0692 | 0.8303 | 0.6284 | 71.68 |
| easy | grid | 0.3 | 0.15 | 0.0692 | 0.8303 | 0.6284 | 67.53 |
| easy | grid | 0.3 | 0.30 | 0.0698 | 0.8346 | 0.6256 | 54.78 |
| easy | grid | 0.5 | 0.15 | 0.0851 | 0.7604 | 0.8253 | 58.67 |
| hard | grid | 0.2 | 0.15 | 0.0604 | 0.7943 | 0.3320 | 211.81 |
| hard | grid | 0.3 | 0.08 | 0.0729 | 0.7024 | 0.4845 | 138.16 |
| hard | grid | 0.3 | 0.15 | 0.0732 | 0.7062 | 0.4861 | 172.79 |
| hard | grid | 0.3 | 0.30 | 0.0739 | 0.7121 | 0.4802 | 161.93 |
| hard | grid | 0.5 | 0.15 | 0.0785 | 0.5721 | 0.6892 | 142.49 |

Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì:

- **`cluster_dist` ảnh hưởng mạnh hơn hẳn `ground_dist`.** Trên dữ liệu tổng hợp có mặt đường phẳng, khi giữ `grid 0.3 m` và đổi `ground_dist` từ 0,08 m lên 0,30 m, các chỉ số P, R và mean IoU chỉ dịch chuyển dưới 0,010. Ngược lại, đổi `cluster_dist` từ 0,2 m lên 0,5 m làm `mean_iou` tăng gấp đôi (0,4130 → 0,8253 ở `easy`; 0,3320 → 0,6892 ở `hard`) trong khi recall giảm rõ rệt (0,8748 → 0,7604 ở `easy`; 0,7943 → 0,5721 ở `hard`).
- **Khoảng cách gom cụm nhỏ (0,2–0,3 m):** gây **tách mảnh (over-segmentation)** — một chiếc xe dài hoặc bị thưa điểm ở tầm xa bị vỡ thành nhiều cụm nhỏ, tạo nhiều `FP near_object` (kéo precision xuống ~0,046 ở `easy`) và hộp fit chỉ ôm một phần thân xe nên `mean_iou` giảm mạnh.
- **Khoảng cách gom cụm lớn (0,5 m grid / 0,8 m DBSCAN):** gom trọn được thân xe nên `mean_iou` cao và ít `FP near_object` hơn, nhưng gây **gộp nhầm (under-segmentation / merge)** giữa hai xe gần nhau hoặc giữa xe với cột/tường lân cận, làm lệch tâm hộp quá 2 m (`FN box_or_merge`) hoặc vượt kích thước trần (`FN size_filter`), khiến recall sụt mạnh đặc biệt ở cảnh đông đúc (`hard`).

## 3. Grid và DBSCAN

So sánh ở `ground_dist = 0.15 m` (trung bình trên seed 0–4 từ `results.json["sweep"]["mean_over_seeds"]`):

| Mức | Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---:|---:|---:|---:|---:|
| easy | grid | 0.3 | 0.0692 | 0.8303 | 0.6284 | 67.53 |
| easy | dbscan | 0.3 | 0.0450 | 0.8517 | 0.4151 | 138.24 |
| easy | grid | 0.5 | 0.0851 | 0.7604 | 0.8253 | 58.67 |
| easy | dbscan | 0.5 | 0.0753 | 0.8229 | 0.6737 | 135.05 |
| hard | grid | 0.3 | 0.0732 | 0.7062 | 0.4861 | 172.79 |
| hard | dbscan | 0.3 | 0.0574 | 0.7886 | 0.3135 | 294.82 |
| hard | grid | 0.5 | 0.0785 | 0.5721 | 0.6892 | 142.49 |
| hard | dbscan | 0.5 | 0.0751 | 0.6948 | 0.5247 | 280.05 |

Nhận xét:

- **Tốc độ:** `grid` nhanh hơn `dbscan` khoảng **1,7–2,3 lần** trên cùng cấu hình khoảng cách (ví dụ ở 0,5 m: 58,67 ms vs 135,05 ms ở `easy`; 142,49 ms vs 280,05 ms ở `hard`) vì `cluster_grid` chỉ cần băm toạ độ vào ô lưới rồi union-find 8-lân cận, còn `dbscan` phải xây cây/lưới lân cận và truy vấn bán kính cho từng điểm.
- **Chất lượng:** Ở cùng con số khoảng cách (0,3 m hay 0,5 m), `grid` với `reach = 1` cho phép hai điểm ở hai ô kề nhau cách tối đa tới $\sim 2\sqrt{2} \cdot \text{cell}$ nối vào cùng cụm, nên `grid` tạo cụm lớn hơn → `mean_iou` và `precision` cao hơn hẳn `dbscan`, nhưng đổi lại `recall` thấp hơn khi các vật đứng gần bị gộp (`hard 0.5 m`: grid R = 0.5721 vs dbscan R = 0.6948). Thực tế `dbscan` ở `eps = 0.5 m` tương đương độ gộp gần với `grid` ở `cell = 0.3 m` (cùng R ≈ 0.82–0.83 và mIoU ≈ 0.63–0.67 ở `easy`).

## 4. L-shape và hộp thẳng trục (AABB)

Số đo từ `results.json["boxes"]` (trung bình trên seed 0–4 với cấu hình mặc định):

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---:|---:|
| easy | 0.6298 | 0.6077 |
| hard | 0.4849 | 0.4859 |

Khi nào L-shape không giúp:

- Ở mức `easy`, L-shape cải thiện mean IoU từ 0.6077 lên 0.6298 (+0.0221) vì nhiều xe xoay góc nghiêng so với trục xe và có hai cạnh chữ L rõ ràng để ước lượng góc `yaw`.
- L-shape **không giúp** (thậm chí xấp xỉ hoặc hơi thấp hơn AABB ở `hard`: 0.4849 vs 0.4859) khi: (1) xe nằm gần như thẳng trục với xe ego (`yaw ≈ 0` hoặc `π/2`), lúc này AABB vốn đã khớp hướng; (2) cụm điểm chỉ chứa một mặt phẳng duy nhất hoặc quá thưa/bị che khuất một phần (thường gặp ở `hard`), hoặc hai cụm gộp lẫn nhau cùng nhiều nhiễu (`noise = 0.06 m`), khiến tiêu chí `closeness` không tìm được góc vuông chữ L rõ rệt và dễ xoay lệch hướng.

## 5. Lỗi cảm biến

Recall, precision và mean IoU theo loại lỗi trên dữ liệu tổng hợp (`easy`, seed 0–4, từ `results.json["faults"]`):

| Loại lỗi | Mức | TP | FP | FN | Precision | Recall | mean IoU | Recall drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0.0 | 210 | 2811 | 42 | 0.0695 | 0.8333 | 0.6298 | 0.0000 |
| noise | 0.05 | 208 | 2924 | 44 | 0.0664 | 0.8254 | 0.5788 | +0.0079 |
| noise | 0.10 | 199 | 2901 | 53 | 0.0642 | 0.7897 | 0.5130 | +0.0437 |
| noise | 0.20 | 161 | 2706 | 91 | 0.0562 | 0.6389 | 0.3613 | +0.1944 |
| dropout | 0.25 | 209 | 3023 | 43 | 0.0647 | 0.8294 | 0.5641 | +0.0040 |
| dropout | 0.50 | 186 | 3049 | 66 | 0.0575 | 0.7381 | 0.4789 | +0.0952 |
| dropout | 0.75 | 107 | 1626 | 145 | 0.0617 | 0.4246 | 0.2945 | +0.4087 |
| sector | 90.0 | 153 | 2082 | 99 | 0.0685 | 0.6071 | 0.6044 | +0.2262 |

Lỗi nào làm recall giảm mạnh nhất, vì sao:

- **`dropout 0.75` (rơi 75% điểm ngẫu nhiên)** làm recall giảm mạnh nhất: từ **0.8333** xuống **0.4246** (`recall_drop = 0.4087`, tức mất gần một nửa số xe phát hiện được), đồng thời `mean_iou` tụt mạnh xuống **0.2945**. Nguyên nhân: khi chỉ giữ lại 25% số điểm, mật độ điểm trên các xe ở tầm trung–xa giảm xuống dưới ngưỡng `min_pts = 8` của bước gom cụm hoặc bị vỡ thành các mảnh nhỏ không đạt ngưỡng kích thước tối thiểu (`min_hgt = 0.8 m`), khiến xe biến mất khỏi đầu ra.
- Đứng thứ hai là `sector 90°` (`recall = 0.6071`, `drop = 0.2262`) vì mất toàn bộ điểm trong một góc phần tư $90^\circ$ nên mọi xe trong cung mù đó không có điểm nào, nhưng các xe ngoài cung vẫn giữ nguyên hình dạng (`mean_iou = 0.6044` gần như không đổi). Đứng thứ ba là `noise 0.20 m` (`recall = 0.6389`, `drop = 0.1944`) làm điểm bị loãng ra ngoài khung, ảnh hưởng mạnh tới hình dạng hộp (`mean_iou` giảm còn `0.3613`).

### Q5b · Giám sát độ tin cậy (Bonus C)

Giá trị chuẩn và ngưỡng học **chỉ trên `DEV_SEEDS = [0, 1, 2]`** (từ `results.json["reliability"]`):

- `nominal_points = 19480.0`, hệ số `k = 0.6` (`tuning score = 0.5880`):
  - `point_retention`: `degraded = 0.7515`, `unreliable = 0.6000`
  - `ground_inlier_ratio`: `degraded = 0.2807`, `unreliable = 0.2299`
  - `fusion_match_rate`: `degraded = 0.5580`, `unreliable = 0.5580`

Tỉ lệ gắn cờ trên tập giữ lại **`HELD_SEEDS = [3, 4]`** (12 khung/điều kiện, từ `results/reliability.csv`):

| Điều kiện | Mức | `dev_flagged` | `held_flagged` (DEGRADED+UNRELIABLE) | `held_unreliable` |
|---|---:|---:|---:|---:|
| none (clean easy) | 0.0 | 0.0000 | 0.1667 | 0.1667 |
| noise | 0.05 | 0.0556 | 0.1667 | 0.1667 |
| noise | 0.10 | 0.1667 | 0.2500 | 0.0833 |
| noise | 0.20 | 1.0000 | 1.0000 | 1.0000 |
| dropout | 0.25 | 0.6667 | 0.5000 | 0.1667 |
| dropout | 0.50 | 1.0000 | 1.0000 | 1.0000 |
| dropout | 0.75 | 1.0000 | 1.0000 | 1.0000 |
| sector | 90.0 | 0.7778 | 0.5833 | 0.3333 |
| extrinsic 0.1 m / 2 deg | 0.1 | 0.3889 | 0.5833 | 0.5833 |
| extrinsic 0.2 m / 5 deg | 0.2 | 0.7778 | 0.9167 | 0.9167 |

Tỉ lệ báo động giả trên dữ liệu sạch held-out (`seed 3–4`):

- **`false_alarm_clean_easy_held = 0.1667`** (2/12 khung); **`false_alarm_clean_hard_held = 0.2500`** (3/12 khung). Cảnh `clean hard` có tỉ lệ báo động giả cao hơn `clean easy` vì mật độ xe, cột (`n_poles = 200` vs `120`) và nhiễu điểm tự nhiên (`0.06` vs `0.02` m) lớn hơn, làm `ground_inlier_ratio` và `fusion_match_rate` giảm xuống dưới ngưỡng ngay cả khi không tiêm lỗi.
- **Khả năng phát hiện và điểm mù:** cờ tin cậy bắt hoàn hảo (1.0000 `UNRELIABLE`) các lỗi nặng `noise 0.20`, `dropout 0.50/0.75`, và bắt rất tốt `extrinsic 0.2 m / 5°` (`0.9167`) nhờ `fusion_match_rate`. Tuy nhiên monitor là bộ giám sát heuristic cấp khung đơn (không phải chứng nhận an toàn): nó kém nhạy với `noise` nhẹ (0.05–0.10 m không đổi tổng số điểm) và bị mù hoàn toàn với lỗi `extrinsic` nếu khung hình không có xe trong tầm nhìn camera (`fusion_match_rate = None` bị bỏ qua).

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): tối đa hoá F1 trung bình (tính từ P và R trung bình trên `dev_seeds = [0, 1, 2]` bằng `python run_all.py select`).
- Cấu hình chọn:
  - `easy`: `dbscan`, `cluster_dist = 0.8` m, `ground_dist = 0.3` m (trên dev seed 0–2: P = 0.0831, R = 0.7745, F1 = 0.1502, mean IoU = 0.8239).
  - `hard`: `grid`, `cluster_dist = 0.5` m, `ground_dist = 0.15` m (trên dev seed 0–2: P = 0.0832, R = 0.6202, F1 = 0.1467, mean IoU = 0.6950).
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU):
  - `easy`: P = **0.0935** / R = **0.8154** / F1 = **0.1678** / mean IoU = **0.8195** (148.69 ms/frame).
  - `hard`: P = **0.0713** / R = **0.5000** / F1 = **0.1249** / mean IoU = **0.6805** (186.79 ms/frame).
- Một rủi ro còn lại khi đưa lên xe thật: trên đường thật có độ dốc thay đổi, gờ đường hoặc ngã tư không phẳng, giả định mặt đường là **một mặt phẳng duy nhất** của RANSAC sẽ sai lệch (xoá mất gầm/thân xe thấp hoặc giữ lại dải mặt đường dốc thành cụm vật cản). Bên cạnh đó, pipeline hình học thuần túy không phân loại được ngữ nghĩa nên sinh quá nhiều `FP clutter` (~95% hộp dự đoán) và nếu chỉ dựa vào camera xác nhận vẫn có thể bị đánh lừa khi camera–LiDAR bất đồng (như kịch bản xe in trên biển quảng cáo hoặc bị tấn công frustum).

## 7. Lệch ngoại tham số camera

Tính độ lệch khi yaw 2° ở khoảng cách 30 m. Đối chiếu hai cấu hình easy (0,1 m, 2°) và (0,2 m, 5°) trong `results/extrinsic.csv`:

- Kết quả tính tay (m): 1.0476 m (từ $30 \cdot \tan 2^\circ = 1{,}0476\text{ m} \approx 1{,}05\text{ m}$; trên ảnh với $f_x = 1000\text{ px}$ gây lệch ngang khoảng $1000 \cdot \tan 2^\circ \approx 34{,}92\text{ px}$).
- Số đo thực nghiệm: cấu hình easy (0,1 m, 2°) cho lệch pixel trung vị 39.8651 px, mean IoU 2D 0.4392, fusion recall (fov) 0.5285 và fusion precision (fov) 0.7831; cấu hình easy (0,2 m, 5°) cho lệch pixel trung vị 97.0848 px, mean IoU 2D 0.1650, fusion recall (fov) 0.2683 và fusion precision (fov) 0.4177.

Bảng đối chiếu bổ sung từ `results/extrinsic.csv` (`easy`):

| dt (m) | yaw (°) | px_median | px_median (<20 m) | px_median (>=20 m) | mean IoU 2D | fusion R (fov) | fusion P (fov) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.7805 | 0.9231 |
| 0.1 | 0.0 | 4.8371 | 6.8323 | 3.1352 | 0.9095 | 0.7805 | 0.9231 |
| 0.0 | 2.0 | 34.9853 | 34.9836 | 34.9876 | 0.4788 | 0.5772 | 0.8256 |
| 0.1 | 2.0 | 39.8651 | 41.5577 | 38.1281 | 0.4392 | 0.5285 | 0.7831 |
| 0.2 | 5.0 | 97.0848 | 100.6523 | 93.7218 | 0.1650 | 0.2683 | 0.4177 |

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:

- Sai số do **tịnh tiến** $\Delta t$ gây lệch trên ảnh $\Delta u \approx f_x \frac{\Delta t}{Z}$, **giảm tỉ lệ nghịch với khoảng cách $Z$**: với $\Delta t = 0{,}1\text{ m}$, vật ở `< 20 m` chỉ lệch `6,83 px`, còn ở `>= 20 m` chỉ còn `3,14 px` (`mean_iou_2d = 0,9095`, `fusion_recall_fov = 0,7805` không đổi so với `dt = 0`).
- Ngược lại, sai số do **quay yaw** $\Delta\theta$ làm lệch vị trí không gian $Z \tan\Delta\theta$ tăng tuyến tính theo khoảng cách và dịch chuyển trên ảnh $\Delta u \approx f_x \tan\Delta\theta$ **gần như không đổi ở mọi cự ly** (`34,98 px` ở `< 20 m` và `34,99 px` ở `>= 20 m` tại 2°, khớp phép tính tay `34,92 px`). Mức dịch ~35–97 px vượt xa bề rộng hộp xe trên ảnh nên IoU 2D tụt dưới ngưỡng `0,3` (`0,4392` ở 2° và `0,1650` ở 5°), khiến bước hợp nhất từ chối cả xe thật (recall rơi từ `0,7805` xuống `0,5285` rồi `0,2683`).

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera, `scope = fov`):

| Mức | Precision trước → sau | Recall trước → sau | TP trước → sau | FP trước → sau | FN trước → sau |
|---|---|---|---|---|---|
| easy (fov) | 0.0874 → 0.9231 | 0.8455 → 0.7805 | 104 → 96 | 1086 → 8 | 19 → 27 |
| hard (fov) | 0.0959 → 0.9167 | 0.7391 → 0.6087 | 187 → 154 | 1763 → 14 | 66 → 99 |

- Trong tầm nhìn camera (`fov`), precision trước/sau: **0.0874 → 0.9231** (`easy`), **0.0959 → 0.9167** (`hard`); recall trước/sau: **0.8455 → 0.7805** (`easy`), **0.7391 → 0.6087** (`hard`). (Nếu tính trên toàn cảnh `all`: `easy` P 0.0695 → 0.1044, R 0.8333 → 0.8016; `hard` P 0.0732 → 0.1042, R 0.7059 → 0.6412 vì hộp ngoài góc nhìn camera không bị lọc).
- Camera ở đây là camera giả lập từ nhãn thật (lạc quan): hộp camera 2D được chiếu trực tiếp từ nhãn ground truth rồi cộng nhiễu biên $\sigma = 4\text{ px}$ và tỉ lệ bỏ sót `miss_rate = 0.10`, **không sinh dương tính giả (hallucinated boxes)** trên nền clutter. Nhờ vậy, bước lọc loại bỏ tới ~99% `FP clutter` trong FOV khiến precision tăng vọt lạc quan hơn hẳn camera detector ngoài đời thực (vốn có FP riêng từ biển quảng cáo hoặc phản chiếu), đồng thời kéo recall giảm một phần do 10% khung bị camera bỏ sót và các xe ghép lệch có `iou_2d < 0.3`.

Độ trễ (`results.json["latency"]`, p50 / p95 ms, 30 khung/cấu hình cho `grid` và `dbscan`):

| Thuật toán | Mức | mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| grid | easy | 130.34 | 106.53 | 199.88 |
| dbscan | easy | 162.90 | 158.30 | 206.81 |
| grid | hard | 125.29 | 117.48 | 184.61 |
| dbscan | hard | 211.61 | 201.25 | 296.91 |

## Bonus (nếu làm)

- **Lựa chọn thực hiện:** **Bonus C — Cờ tin cậy (`lidarlab/reliability.py`)**.
- **Kết quả chính:** Đã cài đặt `reliability_flag` với 3 trạng thái `NORMAL`, `DEGRADED`, `UNRELIABLE` dựa trên 3 tín hiệu runtime (`point_retention`, `ground_inlier_ratio`, `fusion_match_rate`) theo quy tắc worst-signal-wins và bỏ qua tín hiệu `None`. Khi hiệu chỉnh chỉ trên `seed 0–2` (`nominal_points = 19480.0`, `k = 0.6`) và đánh giá trên `seed 3–4`, cờ phát hiện `1.0000` các khung lỗi `noise 0.20`, `dropout 0.50/0.75` và `0.9167` khung lỗi `extrinsic 0.2 m / 5°`, với tỉ lệ báo động giả trên dữ liệu sạch held-out là `0.1667` (`clean easy`) và `0.2500` (`clean hard`). Chi tiết đầy đủ nằm tại mục **Q5b** và tệp `src/av/results/reliability.csv`.

## Ghi nhận hỗ trợ

Sử dụng trợ lý AI hỗ trợ cài đặt khung mã TODO 1–8 và Bonus C theo đặc tả docstring có sẵn, chạy kiểm thử và đối chiếu số liệu từ `results.json` và `results/*.csv` khi tổng hợp báo cáo; toàn bộ kết quả thực nghiệm và kiểm tra tính tất định được xác minh trực tiếp qua `pytest` và `verify.py --rerun`.
