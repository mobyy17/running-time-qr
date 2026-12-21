# Skrip Video — Prediksi Waktu Lari dengan Householder QR

**Mata kuliah:** IF2123 Aljabar Linier dan Geometri — Teknik Informatika ITB
**Penulis:** Muhammad Rafiif Ansyadya (13525037)
**Target durasi:** 17–19 menit (masuk rentang 15–20 menit)
**Format:** screen recording terminal + slide/figur + potongan demo
**Repositori:** https://github.com/mobyy17/running-time-qr

> Catatan bicara: ±135 kata per menit. Bagian bernarasi di bawah ini ditulis untuk
> dibaca langsung. Teks dalam tanda kurung adalah arahan produksi, bukan diucapkan.

---

## Ringkasan alokasi waktu

| Bagian | Durasi | Total kumulatif |
|---|---|---|
| 1. Pembukaan | 0:00–0:50 | 0:50 |
| 2. Latar belakang dan masalah | 0:50–2:30 | 2:30 |
| 3. Landasan teori dan dua model | 2:30–5:30 | 5:30 |
| 4. Data dan prapemrosesan | 5:30–7:00 | 7:00 |
| 5. Implementasi kode | 7:00–9:30 | 9:30 |
| 6. Demo `train.py` dan `predict.py` | 9:30–12:00 | 12:00 |
| 7. Demo `evaluate.py` | 12:00–14:00 | 14:00 |
| 8. Penjelasan per testcase | 14:00–17:50 | 17:50 |
| 9. Keterbatasan, kesimpulan, penutup | 17:50–19:00 | 19:00 |

---

## 1. Pembukaan (0:00–0:50)

**LAYAR:** Judul makalah, nama penulis, NIM, latar belakang ringan (foto/ilustrasi rute Bandung).

**NARASI:**
Halo, saya Muhammad Rafiif Ansyadya, NIM 13525037, mahasiswa Teknik Informatika ITB. Dalam video ini saya akan mendemonstrasikan makalah IF2123 saya yang berjudul *Predicting Personal Running Time on Bandung Routes Using Least-Squares Distance and Grade Models with QR Decomposition*. Kita akan melihat bagaimana least squares dan dekomposisi QR Householder dipakai untuk memprediksi waktu lari saya sendiri di rute-rute Bandung, mulai dari data Strava, pemodelan, implementasi dari nol, sampai pengujian pada 13 test case.

## 2. Latar belakang dan masalah (0:50–2:30)

**LAYAR:** Slide pertanyaan pembuka; rumus Riegel; peta sederhana Bandung utara–selatan.

**NARASI:**
Sebelum lari jarak jauh, saya selalu bertanya: berapa lama saya akan sampai? Aplikasi lari menjawabnya dengan satu rumus untuk semua orang. Yang paling terkenal adalah rumus Riegel, waktu sama dengan a dikali jarak pangkat b, dengan b sekitar 1,06. Angka itu cocok untuk pemegang rekor dunia, belum tentu cocok untuk mahasiswa yang lari beberapa kali seminggu di Bandung.

Bandung juga punya kontur. Kota menurun dari Dago di utara ke pusat kota, jadi rute dengan jarak sama bisa terasa lebih cepat atau lebih lambat tergantung arahnya. Karena itu prediksi yang berguna harus mempertimbangkan dua hal: jarak dan grade atau kemiringan jalan.

Makalah ini menanyakan tiga hal. Pertama, seberapa baik hukum pangkat yang dilatih pada best effort saya sendiri, dan seberapa jauh eksponennya dari 1,06. Kedua, seberapa besar pengaruh grade terhadap pace saya. Ketiga, seberapa akurat gabungan kedua model pada lari 21,5 kilometer yang tidak dipakai saat pelatihan.

## 3. Landasan teori dan dua model (2:30–5:30)

**LAYAR:** Slide least squares, normal equations, QR, Householder; lalu dua sistem linear.

**NARASI:**
Semua bermuara ke least squares. Kalau kita punya sistem Ax = y dengan lebih banyak persamaan daripada variabel, biasanya tidak ada solusi eksak, jadi kita cari x yang meminimalkan panjang residual Ax minus y. Secara geometri, Ax topi adalah proyeksi ortogonal y ke ruang kolom A, dan residualnya ortogonal ke semua kolom A. Dari situ muncul normal equations, A transpose A x topi sama dengan A transpose y.

Masalahnya, menyelesaikan normal equations bisa kehilangan akurasi karena kondisi A transpose A adalah kuadrat dari kondisi A. Kalau A cukup buruk kondisinya, A transpose A jauh lebih buruk. QR menghindari itu. Dengan A sama dengan Q R, di mana Q ortogonal dan R segitiga atas, panjang Ax minus y sama dengan panjang Rx minus Q transpose y. Kita pecah Q transpose y menjadi c1 untuk n entri pertama dan c2 untuk sisanya. Solusinya didapat dari sistem segitiga R1 x topi sama dengan c1 lewat back substitution, dan panjang c2 adalah norm residual akhir. Standard error juga langsung didapat dari R1: variansi s kuadrat adalah norm c2 kuadrat dibagi m minus n, dan matriks kovariansinya s kuadrat dikali R1 transpose R1 invers.

Untuk menghitung R saya memakai refleksi Householder. Untuk vektor v, H sama dengan I minus 2 v v transpose dibagi v transpose v. Untuk mengirim x ke kelipatan e1, kita pilih alpha sama dengan minus sign x1 dikali norm x, lalu v sama dengan x minus alpha e1. H simetris dan ortogonal, dan Hx sama dengan alpha e1. Menerapkannya kolom demi kolom pada A menghasilkan R, dan mengalikan balik refleksinya menghasilkan Q. Metode ini backward stable.

Sekarang dua modelnya. Model jarak adalah rumus Riegel, T sama dengan a D pangkat b. Setelah diambil logaritma, ln T sama dengan ln a ditambah b ln D, yang linear terhadap ln a dan b. Untuk tujuh best effort, ini sistem 7 kali 2. Model grade adalah pace per segmen p i sama dengan a run ditambah beta dikali grade g i. Setiap lari punya intercept sendiri karena tujuan dan effort-nya berbeda, jadi A punya 351 baris dan tujuh kolom: enam kolom indikator lari dan satu kolom grade. Hasilnya beta 847 sekon per kilometer per satuan grade, atau kira-kira 8,5 sekon per kilometer untuk setiap satu persen grade.

Untuk memprediksi rute sepanjang L, waktunya adalah a L pangkat b ditambah koreksi grade. Karena modelnya linear, koreksi totalnya beta dikali delta z dibagi 1000, di mana delta z adalah selisih elevasi finish dan start. Jadi untuk model linear, hanya net elevation yang berpengaruh, bukan bentuk profilnya.

## 4. Data dan prapemrosesan (5:30–7:00)

**LAYAR:** Isi `running-qr/data/`, tabel best effort, tabel enam run, grafik `fig_grade.png`.

**NARASI:**
Data semuanya dari Strava pribadi. Ada tiga berkas utama. `best_efforts.csv` berisi tujuh best effort dari 400 meter sampai 10 kilometer. Kolom `time_clean_s` adalah himpunan bersih: satu lari pada 28 Oktober 2026 punya GPS glitch dengan kecepatan puncak 14 meter per detik, jadi empat effort di dalamnya diganti dengan best effort berikutnya. `train_streams.json` berisi enam lari jalan di Bandung dengan stream waktu, jarak, dan elevasi, masing-masing sekitar 50 sampai 80 meter antar titik. `test_run_2026-12-18.json` adalah lari 21,5 kilometer dari ITB Ganesha ke ITB Jatinangor yang tidak dipakai saat pelatihan.

Setiap lari dipotong menjadi segmen 100 meter dengan interpolasi linear pada batas segmen. Segmen dengan pace di luar 3 sampai 9 menit per kilometer dibuang, karena berisi berhenti, jalan kaki, atau error GPS. Segmen dengan grade di atas 15 persen juga dibuang. Dari 385 segmen tersisa 351. Rentang grade-nya hanya minus 4,5 persen sampai plus 2,8 persen, dan sebagian besar downhill. Ini penting untuk keterbatasan nanti.

## 5. Implementasi kode (7:00–9:30)

**LAYAR:** Buka `running-qr/src/linalg_qr.py`, lalu `running-qr/src/running.py`, lalu skrip utama.

**NARASI:**
Semua ditulis di Python dengan NumPy hanya untuk operasi array. Di `linalg_qr.py`, fungsi `householder_qr` menjalankan loop kolom, menghitung alpha dan v, lalu meng-update A dan Q dengan outer product. `back_substitute` menyelesaikan R1 x sama dengan c1 dari bawah ke atas. `lstsq_qr` memanggil QR, mengambil c1 dan c2, menghitung x, standard error, dan norm residual. Ada juga `classical_gs` dan `modified_gs` untuk perbandingan.

Di `running.py`, `segment_run` melakukan interpolasi dan menghitung grade serta pace setiap 100 meter. `fit_riegel` menyusun matriks 7 kali 2 dari log jarak dan menyelesaikannya dengan `lstsq_qr`. `grade_design` menyusun kolom indikator lari beserta kolom grade, dan `fit_grade` menyelesaikan sistem 351 kali 7. `predict_time` menghitung waktu flat ditambah koreksi grade, dan `hms` memformat detik menjadi jam dan menit.

Skrip utamanya ada empat. `train.py` melatih kedua model dan menyimpan `model.json`. `evaluate.py` menjalankan uji out-of-sample, leave-one-out, perbandingan dengan NumPy, dan uji ortogonalitas. `predict.py` adalah CLI untuk memprediksi rute. `run_testcases.py` menjalankan 13 test case.

## 6. Demo `train.py` dan `predict.py` (9:30–12:00)

**LAYAR:** Terminal di folder `running-qr`. Jalankan perintah satu per satu.

**NARASI:**
Mari kita jalankan. Pertama `python train.py`. Outputnya, model jarak memberi a sama dengan 0,0792 dan b sama dengan 1,188 dengan standard error 0,023. Model grade memberi beta 847 dengan standard error 190, setara 8,47 sekon per kilometer per satu persen grade. Rentang grade minus 4,5 sampai plus 2,8 persen. Model disimpan ke `model.json`.

Sekarang `python predict.py --km 10 --dz -100`. Hasilnya, jarak 10 kilometer, net elevation minus 100 meter, waktu flat 1 jam 14 menit 33 detik, koreksi grade minus 85 detik, prediksi 1 jam 13 menit 9 detik, pace 7 menit 19 per kilometer. Kalau elevasinya nol, waktunya tetap 1:14:33. Kalau plus 100 meter, naik 85 detik menjadi 1:15:58. Untuk 5 kilometer flat hasilnya 32:43. Untuk setengah maraton flat, 21,097 kilometer, hasilnya 3:00:59, tetapi ini ekstrapolasi karena model hanya dilatih sampai 10 kilometer. Terakhir, `python predict.py --stream data/test_run_2026-12-18.json` memberi 3:04:30 untuk lari Ganesha ke Jatinangor.

## 7. Demo `evaluate.py` (12:00–14:00)

**LAYAR:** Terminal, jalankan `python evaluate.py`; sorot bagian output.

**NARASI:**
`python evaluate.py` punya empat bagian. Bagian pertama menguji lari 21,5 kilometer yang belum pernah dilihat model. Jaraknya 21,50 kilometer, net delta z minus 43,9 meter. Prediksi flat 3:05:07, setelah koreksi grade 3:04:30. Waktu bergerak aktualnya 3:00:04, jadi error plus 2,5 persen. Pembanding Riegel klasik dengan b sama dengan 1,06 dari waktu 10 kilometer memberi 2:51:25, error minus 4,8 persen. Jadi model personal lebih dekat.

Bagian kedua adalah leave-one-out pada tujuh best effort. Setiap jarak dikeluarkan, model dilatih ulang pada enam sisanya, lalu memprediksi jarak yang dikeluarkan. Error berkisar dari plus 16,4 persen di 400 meter sampai minus 4,9 persen di 10 kilometer, dan eksponen b tetap antara 1,157 dan 1,200. Error terbesar di ujung karena menjadi ekstrapolasi. Untuk 10 kilometer, model yang hanya tahu sampai 5 kilometer memprediksi 72:39, aktualnya 76:25.

Bagian ketiga membandingkan solver QR saya dengan `numpy.linalg.lstsq`. Selisih maksimumnya 5,8 kali 10 pangkat minus 12. Kondisi A adalah 30,4, sedangkan kondisi A transpose A adalah 924,5, sekitar kuadratnya. Bagian keempat mengukur hilangnya ortogonalitas Q. Untuk matriks grade yang ter-kondisi baik, classical, modified, dan Householder sama-sama di orde 10 pangkat minus 15. Tetapi untuk matriks polinomial ln D dengan kondisi 2,8 kali 10 pangkat 7, classical Gram-Schmidt hanya mencapai 8,8 kali 10 pangkat minus 9, modified 5,6 kali 10 pangkat minus 12, sementara Householder tetap 3,4 kali 10 pangkat minus 16. Inilah alasan Householder dipilih.

## 8. Penjelasan per testcase (14:00–17:50)

**LAYAR:** Buka `running-qr/testcases.json` dan terminal; jalankan `python run_testcases.py`, lalu bahas baris per baris. Setiap baris ditahan beberapa detik agar terbaca.

**NARASI:**
Sekarang bagian terpenting: 13 test case di `run_testcases.py`. Tujuannya memastikan implementasi aljabar linier benar dan prediksi rute sesuai angka yang diharapkan. Semua test case rute memakai toleransi plus minus 2 detik terhadap nilai di `testcases.json`.

Tujuh test case pertama menguji aljabar linier. Test case satu, *QR reconstructs A*. Ini memeriksa Q kali R sama dengan A. Galat maksimumnya 9,2 kali 10 pangkat minus 16, artinya dekomposisi merekonstruksi matriks asli sampai presisi mesin. Test case dua, *Q is orthogonal*. Ini memeriksa Q transpose Q sama dengan matriks identitas. Kalau lolos, panjang vektor terjaga dan Q memang ortogonal. Test case tiga, *R is upper triangular*. Ini memastikan semua entri di bawah diagonal utama R nol, sehingga back substitution valid.

Test case empat, *least squares matches numpy*. Solusi Ax = y dari `lstsq_qr` dibandingkan dengan `numpy.linalg.lstsq` pada matriks acak 8 kali 3. Kalau hasilnya sama, implementasi QR dan back substitution tidak salah. Test case lima, *Householder sends (3,4) to (-5,0)*. Ini uji satu refleksi Householder pada vektor 2 dimensi. Refleksi harus mempertahankan panjang, akar dari 3 kuadrat tambah 4 kuadrat adalah 5, dan membunuh komponen kedua, jadi hasilnya minus 5, nol.

Test case enam, *worked example: R1 from Section III-D*. Ini mencocokkan blok R1 hasil kode dengan perhitungan tangan di makalah untuk matriks 7 kali 2 dari data best effort: minus 2,6458, minus 19,9481 di baris pertama, dan 0, 2,7525 di baris kedua. Ini mengikat kode ke contoh di makalah. Test case tujuh, *small line fit*. Untuk titik 1,1, 2,2, dan 3,2, least squares harus memberi y sama dengan dua per tiga ditambah setengah x. Hasil kode 0,6667 dan 0,5, sesuai. Ini memeriksa kasus kecil yang mudah dicek manual.

Enam test case berikutnya menguji prediksi rute. Test case delapan, *5 km flat track Sabuga*: prediksinya 32:43 atau 1963 detik dan diharapkan sama. Ini baseline jarak pendek. Test case sembilan, *10 km flat*: 1:14:33 atau 4473 detik. Ini menerapkan hukum pangkat secara langsung. Test case sepuluh, *10 km downhill Dago ke kota dengan dz minus 100 meter*: waktu flat 4473 dikurangi 84,7 detik, dibulatkan menjadi 4389 detik atau 1:13:09. Ini memeriksa arah dan besar koreksi grade untuk turunan. Test case sebelas, *10 km uphill kota ke Dago dengan dz plus 100 meter*: 4473 ditambah 84,7 detik menjadi 4558 detik atau 1:15:58. Perhatikan simetrinya, karena modelnya linear.

Test case dua belas, *setengah maraton flat 21,097 kilometer*: prediksinya 10859 detik atau 3:00:59. Ini memang lolos terhadap nilai yang diharapkan, tetapi penting dicatat sebagai ekstrapolasi, karena model jarak hanya dilatih sampai 10 kilometer. Test case tiga belas, *Ganesha ke Jatinangor, lari uji 21,5018 kilometer dengan dz minus 43,9 meter*: prediksi 11070 detik atau 3:04:30. Aktual waktu bergeraknya 10804 detik atau 3:00:04, error plus 2,5 persen. Ini satu-satunya test case dengan data aktual di luar pelatihan, jadi sekaligus uji out-of-sample. Nilai harapannya 11070 detik dengan toleransi 2 detik. Di akhir skrip, semua baris mencetak PASS dan program keluar dengan kode nol.

## 9. Keterbatasan, kesimpulan, penutup (17:50–19:00)

**LAYAR:** Slide kesimpulan, lalu tampilkan URL repositori GitHub dan struktur foldernya.

**NARASI:**
Ada beberapa keterbatasan yang jujur perlu disebut. Penelitian ini hanya mencakup satu pelari, enam lari jalan, dan satu lari uji, jadi hasilnya belum bisa digeneralisasi ke pelari lain. Model grade dilatih pada rentang minus 4,5 sampai plus 2,8 persen dan sebagian besar downhill, sehingga belum bisa berbicara tentang tanjakan curam. Karena modelnya linear terhadap grade, rute yang turun lalu naik lagi akan dianggap saling meniadakan, padahal di kenyataan tetap melelahkan. Setengah maraton juga ekstrapolasi, dan elevasi berasal dari basemap Strava yang halus, ditambah GPS ponsel yang berisik.

Kesimpulannya, hukum pangkat Riegel setelah transformasi log menjadi masalah least squares yang lulus dengan sangat baik, dengan eksponen 1,188, bukan 1,06. Grade menambah sekitar 8,5 sekon per kilometer untuk setiap satu persen kemiringan, dan hasil ini signifikan serta stabil. Gabungan model memprediksi 3:04:30 pada lari 21,5 kilometer, hanya 2,5 persen dari waktu aktual. Householder QR juga terbukti lebih aman daripada Gram-Schmidt pada matriks yang buruk kondisinya.

Kode, data, test case, makalah, dan skrip video ini tersedia di GitHub pada github.com slash mobyy17 slash running-time-qr. Terima kasih sudah menonton.

---

## Catatan produksi

- **Resolusi:** 1920×1080, 30 fps. Rekam terminal dengan font minimal 16 pt dan tema kontras tinggi.
- **Struktur scene OBS:** `Slide`, `Terminal`, `Grafik`, `Repo`. Simpan cadangan rekaman layar per bagian agar mudah disunting.
- **Ritme:** Jangan membaca tabel baris per baris terlalu cepat; beri jeda 2–3 detik setelah setiap test case dan setelah angka penting (b = 1,188; beta = 847; error +2,5%).
- **Visual pendukung:** `docs/figures/fig_riegel.png` untuk model jarak, `docs/figures/fig_grade.png` untuk model grade, `docs/figures/fig_route.png` untuk profil rute Ganesha–Jatinangor, dan `docs/figures/term_*.png` sebagai cadangan bila rekaman terminal gagal.
- **Perintah demo berurutan:**
  1. `cd running-qr`
  2. `python train.py`
  3. `python predict.py --km 10 --dz -100`
  4. `python predict.py --km 10 --dz 0`
  5. `python predict.py --km 10 --dz 100`
  6. `python predict.py --stream data/test_run_2026-12-18.json`
  7. `python evaluate.py`
  8. `python run_testcases.py`
- **Jika waktu melebihi 20 menit:** potong pembahasan teori bagian 3 (2:30–5:30) dan uji ortogonalitas di bagian 7, tetapi jangan potong bagian 8 karena penjelasan per test case diminta eksplisit.
