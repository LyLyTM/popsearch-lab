# popsearch-lab

Tìm quần thể có phân phối tốt hơn (finding a population having the
better distribution), mô phỏng exact ở quy mô nhỏ: chính sách tham lam
theo hậu nghiệm, ngưỡng loại/lấy mẫu/chấp nhận, và điều kiện
`p* = alpha` trong mô hình Bernoulli cùng mật độ tổng quát hữu hạn
kết quả.

**English summary.** Exact rational-arithmetic laboratory for sequential
search over infinitely many populations, each good with prior `alpha`.
Headline Bernoulli case (good `Bernoulli(3/4)`, bad `Bernoulli(1/4)`,
`alpha = 1/2`): the posterior depends only on the net score
`d = successes - failures`, `p_d = 3^d / (1 + 3^d)`. Greedy sampling of
a highest-posterior population matches the finite-horizon optimum in
every census run (0 strictly suboptimal states among 2908 reachable
states at `D = 3, T = 12`), and the expected time to reach `d >= D`
under discard-below-`alpha` is `2, 24/5, 52/7, 400/41, ...` with
increments falling to `2`. For the cost/reward problem the
never-return threshold policy has value `V_D(R) = p_D R - b_D`, a
Bellman certificate verified exactly, and threshold transitions at
`R = 8, 56/3, 368/9, 2672/27, ...`, so `p* = alpha` iff `R <= 8` and
`D*` grows like `log_3 R`. In general
`R_crit = 1 / (alpha (1 - alpha) (2a - 1))`. Pure standard library;
23 unit tests; benchmark of 10 tables in about 8 seconds.

## Nguồn và phạm vi

- Bài báo: Michael N. Katehakis, Sheldon M. Ross, Tianchi Zhao,
  *Finding a Population Having the Better Distribution: Theory and
  Sequential Search*, arXiv:2612.41060 (nộp 24/12/2026),
  https://arxiv.org/abs/2612.41060
- Chỉ đọc abstract. Khẳng định của tác giả (chưa tái lập): vô hạn quần
  thể, mỗi quần thể tốt với mật độ quan sát `f` hoặc xấu với mật độ
  `g`, quần thể chưa lấy mẫu tốt với xác suất tiên nghiệm `alpha`;
  bài toán 1 lấy mẫu tới khi một hậu nghiệm đạt ngưỡng `delta` sao
  cho kỳ vọng số mẫu nhỏ nhất, và bằng hệ số chiết khấu cùng lý
  thuyết chỉ số Gittins, luôn tối ưu khi lấy mẫu quần thể hiện có
  khả năng tốt cao nhất, mở rộng kết quả Chandrasekaran–Karp từ
  Bernoulli sang mật độ tùy ý; bài toán 2 mỗi mẫu tốn 1, có thể dừng
  chấp nhận một quần thể nhận thưởng `R` nếu tốt, và từ điểm bắt đầu
  mới chính sách tối ưu không bao giờ quay lại quần thể đã loại: loại
  dưới `alpha`, lấy mẫu trên `[alpha, p*)`, chấp nhận từ `p*` trở
  lên, kèm điều kiện cần và đủ cho `p* = alpha`, chặn dạng đóng cho
  `p*`, và hai dãy quy hoạch động đơn điệu hội tụ tới hàm giá trị và
  `p*` không cần chiết khấu.
- Lab tự hình thức hoá (không phải chứng minh gốc; chứng minh chỉ số
  Gittins, điều kiện `p* = alpha` và chặn dạng đóng của bài báo cần
  toàn văn): quan sát Bernoulli, quần thể tốt thành công với xác
  suất `a`, quần thể xấu với `1 - a` (ca chính `alpha = 1/2`,
  `a = 3/4`), nên hậu nghiệm chỉ phụ thuộc điểm ròng
  `d = thành công - thất bại`; cộng thêm mô hình mật độ tổng quát hữu
  hạn kết quả cho census tham lam chân trời hữu hạn. Tiêu chí chân
  trời hữu hạn (xác suất chạm ngưỡng trong `T` mẫu) không phải tiêu
  chí của bài báo (kỳ vọng số mẫu / chiết khấu), và lab ghi rõ chỗ
  hai tiêu chí tách nhau.

## Phát hiện chính

- **Tham lam khớp tối ưu Bernoulli**: quy hoạch động chân trời hữu
  hạn trên đa tập điểm `d` của mọi quần thể đã lấy mẫu (quần thể mới
  luôn sẵn có) cho xác suất chạm `d >= D` trong `T` mẫu bằng đúng
  chính sách tham lam lấy mẫu `d` lớn nhất tại mọi `D = 1, 2, 3`,
  `T = 4..12` kiểm; census mọi trạng thái tới được: hành động tham
  lam không bao giờ thua nghiêm ngặt (0/726 trạng thái tại
  `D = 2, T = 10`; 0/2908 tại `D = 3, T = 12`). Luôn lấy quần thể
  mới không bao giờ chạm `D >= 2`; lấy mẫu `d` nhỏ nhất thua xa
  (0,539 so 0,960 tại `D = 2, T = 12`).
- **Thời gian kỳ vọng dạng đóng từng mức**: chính sách loại dưới
  `alpha` (loại `d < 0`, lấy mẫu `0 <= d < D`) cần kỳ vọng
  `b_D = 2, 24/5, 52/7, 400/41, 726/61, ...` mẫu để chạm `d >= D`;
  bước tăng `2, 2,8, 2,63, 2,33, ...` giảm về `2 = 1/(2a - 1)`.
  Vì quần thể mới (`d = 0`) luôn thắng quần thể đã loại (`d < 0`),
  tham lam và loại-không-quay-lại trùng nhau trong luật phân phối ở
  mô hình Bernoulli này.
- **Không loại thì kỳ vọng vô hạn**: bám một quần thể duy nhất không
  bao giờ loại, xác suất từng chạm `d >= D` chỉ là `alpha / p_D`
  (martingale hậu nghiệm): `2/3, 5/9, 14/27` tại `D = 1, 2, 3`, nên
  kỳ vọng thời gian vô hạn. Loại tại `d = -L` rồi bắt đầu lại cho
  kỳ vọng tổng đúng `b_D (L + D)/(D + 1)` (kiểm exact
  `D = 1..4`, `L = 1, 2, 3, 5, 8`): loại càng muộn càng tốn tuyến
  tính theo `L`, loại ngay dưới `alpha` (`L = 1`) là tốt nhất trong
  họ này.
- **Bài toán chi phí/thưởng là họ đường thẳng**: chính sách ngưỡng
  chấp nhận tại `d >= D` có giá trị đúng `V_D(R) = p_D R - b_D`
  (chấp nhận tại `d` xác định nên thưởng kỳ vọng là `R p_D`). Ngưỡng
  tối ưu nhảy tại `R = 8, 56/3 ≈ 18,67, 368/9 ≈ 40,89,
  2672/27 ≈ 98,96, 21464/81 ≈ 264,99, ...`; tỉ số các mốc chuyển
  lõm một lần (2,33 rồi 2,19) rồi tăng về 3 (tỉ số khả năng), nên
  `D*` tăng như `log_3 R` và `p*` tiến về 1 rất chậm theo `R`.
  `p* = alpha` đúng khi `R <= 8` trong ca chính.
- **Chứng chỉ Bellman exact**: hàm giá trị ngưỡng thỏa phương trình
  Bellman `V(d) = max(chấp nhận, lấy mẫu, bắt đầu lại, bỏ cuộc)`
  tại mọi `d` kiểm, với `R = 5, 8, 12, 20, 50, 100`. Biên loại bỏ
  đúng bằng 1 (chi phí một mẫu) tại mọi `R`: lấy mẫu quần thể đã
  loại `d = -1` đưa về hai trạng thái cùng giá trị `V0` nên thua
  đúng chi phí mẫu. Biên chấp nhận tại `D*` tiến về 1 khi `R` lớn;
  biên lấy mẫu tại `D* - 1` nhỏ dần (0,2 tại `R = 20`, 1/41 tại
  `R = 100`).
- **Hiệu ứng cuối chân trời**: quy hoạch động không hạn chế chân
  trời hữu hạn (chấp nhận/lấy mẫu/bỏ cuộc tùy ý trên đa tập) không
  bao giờ lấy mẫu quần thể dưới `alpha` trong census `R = 20, T = 8`
  (0/460 trạng thái), khớp khẳng định không-quay-lại; nhưng với
  `R = 20, 50` nó thắng mọi ngưỡng cố định bị cắt ngắn (khoảng cách
  0,027–0,119) vì gần hạn chót chính sách tối ưu hạ ngưỡng chấp
  nhận — hiệu ứng biên của chân trời hữu hạn, không phải phản ví dụ
  cho chính sách ngưỡng vô hạn, và giá trị vẫn nằm dưới `V0` vô hạn.
- **Mật độ tổng quát: tham lam tách khỏi tối ưu chân trời hữu hạn**:
  với mật độ ba kết quả bất đối xứng `f = (1/2, 1/3, 1/6)`,
  `g = (1/6, 1/4, 7/12)`, `alpha = 1/2`, tham lam bằng tối ưu từ
  điểm bắt đầu mới nhưng thua nghiêm ngặt ở 31/2670 trạng thái tới
  được tại `T = 8`; với `alpha = 1/4`, `delta = 4/5` tham lam thua
  ngay từ điểm bắt đầu (0,468767 so 0,468935 tại `T = 8`, 75 trạng
  thái thua). Hai họ đối xứng (tỉ số khả năng `4/1/1/4` và hình học
  năm kết quả) thì tham lam khớp tối ưu và 0 trạng thái thua. Đây là
  tiêu chí xác suất chạm trong `T` mẫu, không phải kỳ vọng số mẫu
  của bài báo.
- **Ablation `alpha` và độ mạnh tín hiệu `a`**: mốc `p* = alpha` có
  dạng đóng `R_crit = 1 / (alpha (1 - alpha) (2a - 1))` (hệ số xác
  suất dự đoán quần thể mới triệt tiêu), đối xứng `alpha <-> 1 -
  alpha`, giảm khi tín hiệu mạnh: `alpha = 1/2` cho `20, 8, 5` tại
  `a = 3/5, 3/4, 9/10`. Tín hiệu yếu `a = 3/5` giữ `D* = 0` tới
  `R = 20` ở mọi `alpha` kiểm; `alpha` cao chấp nhận sớm hơn nhưng
  giá trị tuyệt đối cao hơn nhờ tiên nghiệm.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 tests, ~2 giây
python3 -m benchmarks.bench             # 10 bảng, ~8 giây
```

Thư viện chuẩn thuần (`fractions`, `functools`). Mọi số liệu đều là
số hữu tỉ exact; số thập phân trong benchmark chỉ để đọc.

## Cấu trúc

- `popsearch/core.py` — hậu nghiệm/dự đoán, thời gian kỳ vọng ngưỡng,
  giá trị ngưỡng và mốc chuyển, chứng chỉ Bellman, chu trình bám-một-
  quần-thể, quy hoạch động chân trời hữu hạn Bernoulli/không hạn
  chế/mật độ tổng quát, census tham lam.
- `tests/test_popsearch.py` — 23 test exact.
- `benchmarks/bench.py` — 10 bảng số liệu.

## Việc tiếp theo (v0.2)

Đọc toàn văn đối chiếu điều kiện `p* = alpha` và chặn dạng đóng gốc;
chỉ số Gittins exact cho quần thể Bernoulli và kiểm chứng tham lam
theo tiêu chí chiết khấu/kỳ vọng số mẫu ở trạng thái tổng quát; dãy
quy hoạch động đơn điệu hai phía hội tụ `p*` của bài báo; mật độ
liên tục rời rạc hoá (chuẩn/Laplace) và ngưỡng `delta` không trùng
mức `d`; số quần thể hữu hạn (hết quần thể mới thì quay lại có còn
thua không).
