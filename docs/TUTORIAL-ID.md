# Belajar Synapse dari nol

Kamu akan melatih model pendinginan di browser, lalu menguji apakah riwayat inspeksi bisa memprediksi ketebalan pipa dua tahun kemudian. Di akhir latihan kamu punya dua file CSV yang bisa dibuka di Excel. Tidak perlu menulis kode Rust untuk mengikuti bagian 1–6.

[Instalasi](#1-instalasi) · [Studio](#2-buka-studio) · [Sensor](#3-latihan-pendinginan) · [Sampel korosi](#4-coba-data-korosi-bawaan) · [CSV sendiri](#5-olah-data-inspeksi-sendiri) · [Eksperimen lain](#6-eksperimen-lain) · [Rust](#7-pakai-synapse-dari-rust) · [Bantuan](#8-jika-ada-masalah)

## 1. Instalasi

Synapse berjalan di CPU. Siapkan koneksi internet untuk mengunduh proyek, Rust, dan paket pendukung saat pertama kali menjalankan perintah. Python, Node.js, dan GPU tidak diperlukan untuk latihan ini.

**Sudah punya folder proyek dan Rust?** Buka terminal di folder yang berisi `Cargo.toml`, `Cargo.lock`, dan `crates`. Langsung ke [cek instalasi](#cek-instalasi).

### Windows

1. Unduh `rustup-init.exe` dari [halaman resmi Rust](https://rust-lang.org/tools/install/). Pilih x64 untuk PC Intel/AMD 64-bit atau ARM64 untuk Windows di ARM.
2. Jalankan pemasang. Jika diminta, pasang Visual Studio C++ Build Tools dengan komponen **Desktop development with C++** dan Windows SDK. Ikuti [panduan Rust untuk Windows](https://rust-lang.github.io/rustup/installation/windows-msvc.html) bila pemasang meminta pilihan tambahan.
3. Lanjutkan instalasi Rust dengan pilihan standar. Tutup dan buka kembali PowerShell supaya perintah baru dikenali.

### macOS atau Linux

Di macOS, jalankan `xcode-select --install` bila alat pengembang belum ada. Di Ubuntu atau Debian, siapkan alat kompilasi dengan dua perintah ini.

```bash
sudo apt update
sudo apt install build-essential curl
```

Di macOS atau Linux, ikuti [panduan instalasi resmi Rust](https://doc.rust-lang.org/book/ch01-01-installation.html). Perintah berikut mengunduh dan menjalankan pemasang resmi. Pilih instalasi standar, lalu buka ulang terminal.

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Ambil proyek

Pilih salah satu cara berikut. Kalau sudah punya salinan proyek, gunakan folder itu.

- **Tanpa Git** — buka [repositori Synapse](https://github.com/dead14/synapseML), pilih **Code → Download ZIP**, lalu ekstrak. Buka folder hasil ekstraksi sampai terlihat `Cargo.toml` dan `crates`. Di Windows, ketik `powershell` di bilah alamat File Explorer dan tekan Enter.
- **Dengan Git** — bila [Git](https://git-scm.com/downloads/) sudah terpasang, buka terminal di folder tempat kamu menyimpan proyek dan jalankan kedua baris ini satu per satu.

```shell
git clone https://github.com/dead14/synapseML.git
cd synapseML
```

Jika proyek sudah ada di `E:\Framework`, contoh perintah PowerShell untuk masuk ke sana adalah `Set-Location "E:\Framework"`. Sesuaikan dengan lokasi di komputermu.

### Cek instalasi

Jalankan perintah berikut **satu per satu**. Semua perintah Cargo di panduan ini dijalankan dari folder utama proyek.

```shell
rustc --version
cargo --version
cargo run --release --locked -p synapse-cli -- doctor
```

Dua baris pertama menampilkan versi kompiler Rust dan Cargo. Perintah ketiga mengunduh dependensi, membangun aplikasi, lalu menampilkan informasi komputer. Tunggu saat muncul `Compiling`. Jika ada baris `Active Backend` dengan `synapse-cpu-reference (Cpu)`, kamu sudah bisa lanjut. Status CUDA `unsupported` tidak menghalangi latihan CPU.

Cara membaca perintah panjang itu cukup sederhana.

| Bagian | Arti |
| --- | --- |
| `cargo run` | Bangun aplikasi jika perlu, lalu jalankan |
| `--release` | Gunakan versi yang dioptimalkan agar pelatihan lebih cepat |
| `--locked` | Pakai versi dependensi yang tercatat di `Cargo.lock` |
| `-p synapse-cli` | Pilih paket aplikasi terminal dalam proyek ini |
| `-- doctor` | Tanda `--` memisahkan opsi Cargo dari perintah yang diterima Synapse |

Untuk melihat daftar perintah dan opsi, jalankan `cargo run --release --locked -p synapse-cli -- --help`.

## 2. Buka Studio

```shell
cargo run --release --locked -p synapse-cli -- studio
```

Browser biasanya terbuka otomatis. Jika belum, buka [http://127.0.0.1:7860](http://127.0.0.1:7860). Biarkan terminal tetap terbuka karena server lokal berjalan di sana. Untuk menjalankan latihan terminal lain, buka terminal kedua di folder proyek atau hentikan Studio dengan `Ctrl+C` setelah mengekspor hasil.

| Tujuan | Pilih menu | Data yang dipakai |
| --- | --- | --- |
| Membuat model dengan persamaan sendiri | **Build predictor** | Tempel teks CSV sensor di langkah 3 |
| Membandingkan solusi dengan rumus acuan | **PINN & PDE solver** | Masalah matematika bawaan |
| Mengevaluasi inspeksi pipa | **Corrosion integrity** | Sampel 32 sambungan. Untuk file sendiri gunakan [CLI](#5-olah-data-inspeksi-sendiri) |
| Mencoba klasifikasi gambar | **CNN-F1 trainer** | Gambar sintetis bawaan |
| Memeriksa rencana komputasi atau turunan | **Memory & planner** atau **Doctor & AD checks** | Contoh dan pemeriksaan bawaan |

## 3. Latihan pendinginan

Bayangkan sensor membaca suhu yang sudah dinyatakan pada skala relatif. Suhu awalnya `1.0` dan suhu lingkungan `0.25`. Kita ingin mengetahui suhu pada waktu `2` dari tiga pembacaan sebelumnya.

Synapse memakai **PINN**, yaitu jaringan saraf yang belajar dari data sekaligus persamaan fisika. Di latihan ini, persamaan memberi tahu model bahwa suhu turun lebih cepat saat selisihnya dengan suhu lingkungan lebih besar.

### Masukkan persamaan dan data

1. Di **Build predictor → Domain**, pilih **Newton cooling ODE**. Template ini mengisi semua langkah, jadi pilih sebelum memasukkan data sendiri. Pastikan `t_min = 0` dan `t_max = 3`. Klik **Next: enter math equation**.
2. Di **Equation**, biarkan `u_t + 0.8 * (u - 0.25) = 0`. Simbol `u` berarti suhu relatif dan `u_t` berarti laju perubahannya terhadap waktu. Biarkan **Discover unknown physical parameter** nonaktif karena koefisien `0.8` sudah diberikan. Lanjutkan ke **Conditions & data**.
3. Isi **Initial condition** dengan `1.0`. Kosongkan **Initial derivative**. Salin seluruh isi [pendinginan.csv](contoh/pendinginan.csv) di bawah ke **Optional CSV sensor observations**. Baris pertama berisi nama kolom.

```csv
t,u
0.5,0.752740
1.0,0.586997
1.5,0.475896
```

![Langkah ketiga dengan nilai awal 1.0 dan tiga baris pengamatan pada kotak CSV](contoh/studio-csv.png)

### Latih dan cek satu prediksi

1. Klik **Next: train & predict**. Untuk mengulang latihan, pakai **Hidden layer width** `20`, **Collocation points** `120`, **Adam epochs** `500`, dan **L-BFGS polish iters** `100`.
2. Klik **Train custom predictor** sekali dan tunggu sampai muncul **Active predictor ID**. Pastikan **Sensor rows fused** bernilai `3`. Jika jumlahnya salah, periksa teks CSV dan latih ulang.
3. Studio mula-mula menampilkan hasil di tengah rentang waktu. Ganti **Query time t** menjadi `2` dan klik **Predict value**. Baca **Predicted u**.
4. Klik **Export curve CSV**. Periksa folder unduhan browser. File `synapse_pred-…_predictions.csv` berisi 41 titik dengan kolom `coord,u_predicted`. Untuk latihan ini `coord` adalah waktu.

**Cek pemahaman.** Data latihan dibuat dari rumus `u(t) = 0.25 + 0.75 * exp(-0.8 * t)`. Pada `t = 2`, rumus menghasilkan sekitar `0.401422`. Saat dicoba di Studio, model menghasilkan `0.401454`. Selisih absolutnya sekitar `0.000032`. Angka terakhir bisa berbeda. Nilai ini menguji konsistensi dengan rumus yang dipakai untuk membuat data.

**Simpan sebelum keluar.** Model dari Build predictor disimpan dalam memori server. Memulai ulang server menghapus model tersebut. CSV ekspor menyimpan nilai kurva. Simpan juga persamaan, data masukan, dan pengaturan agar latihan dapat diulang.

### Ganti dengan data sensor sendiri

- Jika besaran hanya berubah terhadap waktu, pilih **1D ODE u(t)**. Urutan kolomnya `t,u`. Gunakan persamaan yang sesuai dengan prosesmu. Contohnya, bila waktu diubah dari jam ke menit, koefisien `0.8` per jam berubah menjadi `0.8 / 60` per menit.
- Jika besaran juga berubah terhadap posisi, pilih **Heat 1D PDE**. Formatnya `x,t,u`. Untuk template bawaan, posisi dan waktu berada antara `0` dan `1`. Nilai awal `sin(pi * x)` dan batas kiri serta kanan `0` sudah terisi. Contoh baris pengamatan adalah `0.5,0.25,0.7810`. Saat memprediksi, isi `x` serta `t`. Kurva ekspor menunjukkan posisi pada waktu tengah.
- Susun kolom sesuai urutan tersebut. Hindari kolom tambahan, sel kosong, dan koma desimal. Builder membaca berdasarkan posisi. Tempel isi CSV, termasuk header di baris pertama.
- Sisihkan beberapa pembacaan sebelum menempelkan data. Semua baris yang ditempel ikut pelatihan. Setelah model selesai, masukkan koordinat yang disisihkan satu per satu dan bandingkan hasilnya dengan nilai yang kamu simpan.
- Jika koefisien belum diketahui, coba template **Inverse sensor calibration**. Periksa data bawaan di langkah 3, latih, lalu lihat **Identified parameter**. Simbol `alpha`, `nu`, `k`, dan `p0` merujuk ke satu parameter yang sama. Untuk koefisien tetap, tulis angkanya langsung.

**Arti empat pengaturan.** Lebar lapisan mengatur banyaknya neuron per lapisan tersembunyi. Titik kolokasi adalah lokasi tempat model memeriksa persamaan. Epoch Adam mengatur jumlah putaran pelatihan awal. Iterasi L-BFGS menyempurnakan hasilnya. Ubah satu pengaturan setiap kali bereksperimen dan bandingkan galat pada data yang disisihkan.

## 4. Coba data korosi bawaan

Di sini pertanyaannya adalah seberapa dekat prediksi dengan hasil inspeksi yang sudah diketahui. Synapse menyembunyikan ketebalan pada inspeksi terakhir selama pelatihan, lalu membandingkan prediksi dengan nilai tersebut. Ini disebut **evaluasi historis**.

1. Di Studio, buka **Corrosion integrity**. Klik **Sample CSV** untuk melihat masukan. Ada 32 sambungan dengan empat waktu pengamatan per sambungan.
2. Klik **Evaluate ILI sample**. Untuk setiap sambungan, model memakai tahun `0`, `2`, dan `4` untuk memperkirakan tahun `6`. Waktu dihitung dari inspeksi pertama.
3. Lihat tabel **Forecast errors at the fourth inspection**. Bandingkan **Hybrid model** dengan **Last reading**, yaitu tebakan sederhana bahwa ketebalan tetap sama dengan pembacaan sebelumnya.
4. Klik **Export predictions** untuk menyimpan `ili-forecasts.csv`. Hasilnya satu baris per sambungan. Tombol **Open synthetic ILI/UT demo** membuka simulasi terpisah.

![Hasil evaluasi ILI di Studio dengan galat kedua metode dan tabel per sambungan](contoh/studio-ili.png)

Periksa sambungan `260` di terminal dengan perintah berikut.

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --joint-id 260
```

Hasil model sekitar `6.3819` mm. Nilai yang diamati `6.7500` mm, sedangkan pembacaan sebelumnya `7.0300` mm. Jarak prediksi model dari pengamatan adalah `0.3681` mm. Memakai pembacaan sebelumnya menghasilkan jarak `0.2800` mm.

Pada seluruh sampel, **pembacaan terakhir menghasilkan galat lebih kecil**. MAE-nya sekitar `0.2413` mm dibanding `0.4344` mm untuk model hybrid. Ini contoh mengapa kita perlu menghitung galat pada data uji.

**Batas interpretasi.** [Dataset asli Yarveisy, Khan dan Abbassi](https://doi.org/10.17632/c2h2jf5c54.1) memuat cacat korosi eksternal. Sampel ini memperkirakan ketebalan minimum per sambungan dari ketebalan nominal dikurangi kedalaman cacat terbesar. Cacat terdalam dapat berganti antarinspeksi. Data ini tidak cukup untuk menetapkan umur aman pipa atau probabilitas kegagalan. Lihat [cara pemilihan sampel dan pengolahan data lengkap](../crates/synapse-corrosion/data/README.md).

## 5. Olah data inspeksi sendiri

### Coba dulu dengan file latihan

Buka [inspeksi.csv](contoh/inspeksi.csv). Delapan baris data simulasi ini mewakili dua sambungan yang masing-masing diperiksa empat kali.

```csv
joint_id,time_years,source,thickness_mm
101,0,UT,8.00
101,1,UT,7.92
101,2,UT,7.85
101,3,UT,7.78
102,0,ILI,9.00
102,1,ILI,8.95
102,2,ILI,8.90
102,3,ILI,8.86
```

Jalankan dari folder utama proyek. File masukan sudah tersedia di repositori.

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --input docs/contoh/inspeksi.csv --export hasil-latihan.csv
```

Buka `hasil-latihan.csv` di folder utama. Ada dua baris hasil, satu untuk `101` dan satu untuk `102`. Jika ingin mengulang, pilih nama keluaran baru seperti `hasil-latihan-2.csv`. Perintah `corrosion-eval` menolak menimpa file yang sudah ada.

### Siapkan tabel dari Excel atau aplikasi lain

Kerjakan pada salinan data. Sisakan satu baris untuk setiap pasangan sambungan dan waktu. Gunakan nama kolom berikut persis seperti tertulis.

| Nama kolom | Isi | Contoh |
| --- | --- | --- |
| `joint_id` | Bilangan bulat tanpa tanda. Satu ID untuk satu riwayat lokasi yang sama | `101` |
| `time_years` | Waktu dalam tahun, minimal nol | `1.5` untuk 18 bulan |
| `source` | `ILI` untuk inspeksi dari dalam pipa atau `UT` untuk pengukuran ultrasonik | `UT` |
| `thickness_mm` | Ketebalan dinding tersisa dalam mm, lebih besar dari nol | `7.85` |
| `std_dev_mm` | Opsional. Simpangan baku pengukuran dalam mm, lebih besar dari nol | `0.08` |

1. **Samakan identitas titik.** Jika label sumber berbentuk `P-01`, beri ID angka dan simpan tabel pemetaannya di file terpisah. Jangan gabungkan lokasi atau jalur pipa berbeda yang kebetulan punya nomor sama. ID `001` dan `1` dibaca sebagai angka yang sama.
2. **Ubah tanggal menjadi durasi.** Untuk inspeksi setiap 1 Januari pada 2021, 2022, 2023, dan 2024, isi `0, 1, 2, 3` di empat baris. Bila jaraknya tidak teratur, hitung selisih hari dari inspeksi pertama sambungan itu dan bagi dengan `365.25`. Pertahankan cukup angka desimal agar waktu yang berbeda tidak membulat ke angka yang sama.
3. **Periksa besaran dan satuan.** Jika tabel sudah berisi ketebalan tersisa, gunakan langsung. Bila data hanya mencantumkan kedalaman kehilangan logam `1.2` mm dari dinding nominal `9.0` mm, perkiraan ketebalan tersisa adalah `9.0 - 1.2 = 7.8` mm. Pastikan kedua angka memang merujuk lokasi dan satuan yang sama.
4. **Periksa kelengkapan.** Setiap ID perlu setidaknya tiga waktu berbeda. Jika ada dua bacaan pada waktu yang sama, periksa catatan sumber dan selesaikan duplikasi sebelum ekspor. Jangan mengisi data hilang dengan nol. Jika ketidakpastian tidak diketahui, hilangkan seluruh kolom `std_dev_mm`. Nilai yang lebih kecil memberi bobot lebih besar dalam kelompok sumber yang sama.
5. **Ekspor sebagai CSV UTF-8** dengan nama `inspeksi-saya.csv` di folder utama proyek. Simpan hanya kolom yang didukung. Buka file di editor teks dan cek satu baris, misalnya `101,1.5,UT,7.85`. Pemisah kolom harus koma dan tanda desimal harus titik. Jika hasilnya `101;1,5;UT;7,85`, atur ulang pemisah saat ekspor. Mengganti setiap koma sekaligus bisa merusak angka.
6. **Lindungi data asli.** Simpan salinan utama dan hasil penting di luar `target`, karena `cargo clean` menghapus isi folder itu. Periksa izin berbagi sebelum memasukkan data lapangan ke repositori.

### Jalankan dan periksa hasil

Ganti `101` dengan ID yang ada di filemu. Opsi `--input` memilih file, `--joint-id` membatasi pelatihan ke satu sambungan, dan `--prior-rate` memberi dugaan awal laju korosi dalam mm/tahun. Nilai bawaan `0.05` adalah asumsi latihan. Gunakan nilai positif yang punya dasar untuk datamu.

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --input "inspeksi-saya.csv" --joint-id 101 --prior-rate 0.05
```

Seluruh file divalidasi sebelum penyaringan ID. Jika satu sambungan lain punya baris bermasalah, perbaiki baris itu atau buat salinan kecil khusus satu ID. Jika sudah siap, jalankan semua sambungan.

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --input "inspeksi-saya.csv" --export "hasil-saya.csv"
```

Setiap sambungan dilatih terpisah. Semakin banyak ID, semakin lama prosesnya. Jika file berada di lokasi lain, gunakan path lengkap dalam tanda kutip, misalnya `--input "D:\Data Pipa\inspeksi-saya.csv"`.

**Cara membaca hasil.** Pada contoh latihan, baris untuk sambungan `101` kira-kira seperti berikut setelah pembulatan.

| Kolom | Nilai | Makna |
| --- | ---: | --- |
| `joint_id` | 101 | Sambungan yang diuji |
| `train_count` | 3 | Jumlah pembacaan yang dipakai untuk belajar |
| `last_time_years` | 2 | Waktu pembacaan terakhir saat pelatihan |
| `test_time_years` | 3 | Waktu pengujian |
| `last_mm` | 7.8500 | Pembacaan terakhir saat pelatihan |
| `predicted_mm` | 7.6924 | Perkiraan model |
| `observed_mm` | 7.7800 | Pembacaan aktual yang disisihkan |
| `error_mm` | −0.0876 | Prediksi dikurangi pengamatan. Tanda negatif berarti model memperkirakan dinding lebih tipis |

Di terminal, **MAE** adalah rata-rata besar galat tanpa memperhatikan tanda. **RMSE** lebih peka terhadap galat besar karena selisih dikuadratkan sebelum dirata-ratakan dan diambil akarnya. Keduanya dalam mm dan makin kecil makin baik. Untuk dua sambungan latihan, MAE model sekitar `0.10702` mm. MAE pembacaan terakhir sekitar `0.05500` mm.

Jika ingin menelusuri kesalahan terbesar, buka CSV lewat menu impor teks/CSV di Excel, gunakan pemisah koma dan pastikan angka bertitik terbaca sebagai angka. Pada kolom baru di sebelah kanan, masukkan `=ABS(H2)` untuk baris data pertama. Salin rumus ke bawah, lalu urutkan **seluruh tabel** menurut kolom itu dari terbesar ke terkecil.

> `corrosion-eval` selalu menyisihkan pengamatan terakhir yang benar-benar ada. Jangan menambahkan baris masa depan berisi ketebalan rekaan. Bila kamu mengubah pengaturan berkali-kali setelah melihat hasil uji, sisihkan periode atau lokasi lain untuk evaluasi akhir.

## 6. Eksperimen lain

### Bandingkan model dengan solusi yang diketahui

Di Studio, pilih **PINN & PDE solver → Decay ODE → Run PINN solver**. Setelah selesai, lihat grafik prediksi dan solusi acuan. Tombol **Export CSV** menyimpan data grafik. Untuk menjalankan contoh peluruhan dari terminal, gunakan perintah berikut.

```shell
cargo run --release --locked -p synapse-cli -- benchmark --name decay
```

Persamaannya `du/dt + 1.5 * u = 0` dengan nilai awal `1`. Acuannya `exp(-1.5 * t)`. Pada uji lokal, **Relative L2 Error** sekitar `3.45e-5` atau `0.0000345`. Angka ini mengukur besar selisih keseluruhan relatif terhadap besar solusi acuan. **Final Loss** mengukur sasaran yang diminimalkan saat pelatihan. Untuk menilai akurasi, bandingkan prediksi dengan acuan atau data uji juga.

Ganti `decay` dengan `harmonic`, `poisson`, `heat`, `val02-heat`, `inverse-heat`, atau `corrosion` untuk mencoba kasus lain. Opsi `all` menjalankan semuanya. Benchmark `corrosion` memakai simulasi. Sampel lapangan tersedia lewat `corrosion-eval`.

### Latih pengklasifikasi gambar

Pilih **CNN-F1 trainer → Train CNN-F1** atau jalankan latihan singkat berikut.

```shell
cargo run --release --locked -p synapse-cli -- cnn-train --effective-batch 10 --microbatch 2 --tile-rows 4 --steps 4 --manifest target/latihan-cnn.json
```

Perintah ini memakai 10 gambar sintetis per pembaruan bobot, memproses dua gambar sekaligus, lalu mengulang pembaruan empat kali. `--tile-rows` mengatur jumlah baris keluaran yang diproses per bagian konvolusi. Lihat perubahan `loss` dan `acc`. Akurasi dihitung pada gambar latihan yang sama. Perintah ini belum menerima folder gambar pengguna. File JSON berisi catatan eksperimen dan metrik. Bobot model tidak disimpan dalam file itu.

### Periksa mesin komputasi

```shell
cargo run --release --locked -p synapse-cli -- verify-ad
cargo run --release --locked -p synapse-cli -- plan-demo
cargo test --workspace --release --locked
```

- `verify-ad` memeriksa turunan otomatis. Baca baris akhir `STATUS: PASS` atau `STATUS: FAIL`. Pesan `UNIDENTIFIABLE DATASET` pada kasus negatif memang disengaja untuk menguji apakah sensor yang kurang informatif terdeteksi.
- `plan-demo` memperlihatkan cara memilih rencana komputasi dan menghitung kebutuhan memori untuk contoh bawaan. Angka memori kerja yang ditampilkan tidak mencakup seluruh RAM proses.
- `cargo test` menjalankan pengujian semua paket. Tunggu sampai terminal kembali menerima perintah. Periksa apakah ada `FAILED`. Beberapa uji persamaan panas dapat berjalan lebih dari satu menit.

## 7. Pakai Synapse dari Rust

Bagian ini opsional. Mulailah dari contoh yang sudah bisa dikompilasi, lalu ubah satu nilai untuk melihat dampaknya.

```shell
cargo run --release --locked -p synapse-physics --example autodiff_dual
cargo run --release --locked -p synapse-physics --example exponential_decay
```

Pada contoh pertama, cari `value=4, derivative=4`. Untuk `f(x) = x²` di `x = 2`, nilai fungsi dan turunannya sama-sama 4. Lihat [kode turunan otomatis](../crates/synapse-physics/examples/autodiff_dual.rs).

### Ubah model peluruhan

1. Salin [exponential_decay.rs](../crates/synapse-physics/examples/exponential_decay.rs) ke folder yang sama dengan nama `latihan_decay.rs`. Gunakan editor teks atau fitur salin file.
2. Cari `let k = 1.5;` dan ganti dengan `let k = 0.8;`. Koefisien lebih kecil membuat nilai turun lebih lambat. Acuan validasi dalam contoh ini juga menggunakan `k`.
3. Tepat setelah `let sol = solver.train()?;`, tambahkan baris berikut dan simpan file.

```rust
println!("Prediksi saat t = 1 adalah {:.6}", sol.predict(&[1.0]));
```

Jalankan salinanmu dari folder utama.

```shell
cargo run --release --locked -p synapse-physics --example latihan_decay
```

Cari prediksi sekitar `0.449329`, yaitu `exp(-0.8)`. Untuk membaca kodenya, mulai dari `Interval` yang menentukan rentang waktu. `MLP::builder()` membuat jaringan, `ODE::new` mendefinisikan persamaan, dan `Problem::new` memasangkan persamaan dengan kondisi awal. Setelah `train()` selesai, gunakan `predict` untuk satu titik atau `validate` untuk banyak titik.

Contoh lanjutan tersedia untuk [osilasi harmonik](../crates/synapse-physics/examples/harmonic_oscillator.rs), [persamaan panas](../crates/synapse-physics/examples/heat_equation.rs), dan [simulasi korosi](../crates/synapse-physics/examples/corrosion_growth.rs). Gunakan nama file tanpa akhiran `.rs` setelah `--example`.

## 8. Jika ada masalah

| Gejala | Yang perlu diperiksa |
| --- | --- |
| `cargo` atau `rustc` tidak dikenali | Buka ulang terminal. Pastikan Rust terpasang dan direktori `.cargo/bin` pengguna masuk ke `PATH`. |
| `link.exe` atau `linker cc not found` | Di Windows, periksa komponen C++ dan Windows SDK. Di macOS atau Linux, ikuti bagian alat kompilasi pada [instalasi](#1-instalasi). |
| `could not find Cargo.toml` | Masuk ke folder utama. Di PowerShell, `Test-Path .\Cargo.toml` harus menghasilkan `True`. Periksa apakah hasil ekstraksi ZIP memiliki folder bertingkat. |
| Versi Rust terlalu lama | Jika memakai rustup, jalankan `rustup update stable`, lalu cek lagi `rustc --version`. |
| `Address already in use` | Pilih port lain dengan `cargo run --release --locked -p synapse-cli -- studio --port 7861 --no-open` lalu buka [port 7861](http://127.0.0.1:7861). |
| Browser tidak terhubung | Pastikan terminal server tetap terbuka dan alamat sesuai dengan baris `URL` yang dicetak Studio. |
| `Unknown symbol` atau `Unexpected token` | Gunakan `u_t` untuk turunan waktu dan `u_xx` untuk turunan ruang kedua. Tulis perkalian secara eksplisit, misalnya `0.8 * u`. |
| `Sensor rows fused` tidak sesuai | Pastikan header ada di baris pertama, urutan kolom benar, dan tidak ada baris atau sel kosong. Klik **Train custom predictor** lagi setelah mengedit data. |
| `unknown field` atau `missing field` | Cocokkan header dengan [contoh inspeksi](contoh/inspeksi.csv). Pastikan file masukan berisi pengukuran asli dan tidak tertukar dengan file hasil prediksi. |
| `needs at least three readings with unique times` | Periksa semua ID. Setiap ID perlu minimal tiga baris dengan waktu berbeda dan tanpa duplikasi. |
| `Joint ID not found` | Pastikan ID ada di file yang dipilih. Tanpa `--input`, aplikasi memakai sampel bawaan. |
| File hasil sudah ada atau tidak bisa dibuat | Pilih nama keluaran baru di folder yang sudah ada dan dapat ditulisi. Pastikan file tidak terkunci di aplikasi lain. |
| Semua angka masuk satu kolom di Excel | Impor ulang sebagai teks/CSV, pilih koma sebagai pemisah kolom dan titik sebagai desimal. |
| Model hilang setelah server ditutup | Buka kembali Studio, masukkan konfigurasi dan data yang disimpan, lalu latih ulang. |

[Kembali ke README](../README.md)
