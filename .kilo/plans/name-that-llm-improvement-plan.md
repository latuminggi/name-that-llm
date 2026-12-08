# Plan: Tingkatkan Skor Kompetisi Kaggle "Name That LLM"

## Konteks
- Kompetisi: Name That LLM (multi-class text classification: teks -> LLM pembuat)
- Skor terbaik saat ini: 0.425 (notebook terakhir: `name-that-llm-modernbert-large-tf-idf-blend-ald`)
- Model saat ini: ModernBERT-large + TF-IDF blend
- Masalah yang dicurigai: training tidak menyimpan checkpoint; ragu apakah model salah dipilih

## Keputusan Arsitektur
**Tetap lanjutkan dengan model yang sudah dipilih (ModernBERT-large + TF-IDF) sebagai baseline, tetapi perbaiki pipeline training terlebih dahulu sebelum mempertimbangkan pergantian model.** Jangan beralih model sepenuhnya saat ini karena:
1. Tidak ada bukti bahwa arsitektur saat ini adalah botleneck utama — kemungkinan besar masalah adalah tidaknya checkpoint / CV / ensembling yang andal.
2. Pergantian model memerlukan retraining dari nol dan akan menghabiskan submission slot tanpa jaminan improvement.
3. Blend TF-IDF + transformer adalah pendekatan yang valid dan sering menembus top leaderboard dalam kompetisi deteksi/atribusi LLM.

Kriteria pergantian model (hanya jika diterapkan semua poin di bawah dan skor masih stagnan 2-3 putaran submit):
- Coba DeBERTa-v3-large / RoBERTa-large / E5-large sebagai encoder pengganti ModernBERT
- Bandingkan dengan validasi konsisten (k-fold) sebelum submit

## Tindakan Prioritas Tinggi (segera dilakukan)

### 1. Simpan checkpoint terbaik selama training
Masalah utama yang disebutkan: training tidak menyimpan hasil sebelumnya. Perbaiki agar:
- Setiap epoch, evaluasi pada validation set
- Simpan model (state_dict) dengan validation score terbaik (loss terendah / accuracy tertinggi, tergantung metrik kompetisi)
- Saat inference, muat checkpoint terbaik, bukan model dari epoch terakhir
- Opsional: simpan checkpoint setiap N epoch untuk resume jika training terganggu (Kaggle kernel bisa terputus)

### 2. Implementasikan k-fold Cross-Validation (minimal 5-fold)
Hindari evaluasi pada satu split train/val saja yang mungkin tidak representatif. Dengan k-fold:
- Dapatkan estimasi skor yang lebih stabil dan kurang overfit
- Dapatkan banyak model (satu per fold) yang siap untuk di-ensemble/blend
- Pengambilan keputusan pergantian model menjadi lebih berbasis data

### 3. Blend / Ensemble prediksi
Notebook sudah menyebutkan "blend" namun pastikan prosesnya benar:
- Kumpulkan prediksi (probabilitas per kelas) dari setiap fold / model
- Blend dengan rata-rata tertimbang (weighted average) atau stacking sederhana (logistic regression / model kecil pada out-of-fold prediksi)
- Tuning bobot pada validation set, jangan langsung pada test/public leaderboard

### 4. Verifikasi metrik kompetisi
Pastikan metrik yang dioptimasi sesuai kompetisi (apakah log loss, accuracy, atau macro-F1) dan arahnya (naik/turun lebih baik). Jika log loss, optimalkan probabilitas terkalibrasi, bukan hanya label preds.

## Tindakan Sedang (setelah checkpoint + CV berjalan)

### 5. Feature engineering tambahan (ringan, tinggi efek)
Tambahkan fitur ringan sebagai tambahan pada embedding transformer:
- Panjang teks, jumlah kata/kata unik, rasio huruf besar
- Jumlah tanda baca, kata polaritas sederhana
- Perplexity dari bahasa model kecil (jika tersedia/waktu izinkan)
Gabungkan dengan TF-IDF atau sampaikan sebagai fitur tambahan ke classifier akhir.

### 6. Coba model alternatif pada satu fold
Jangan ganti seluruh pipeline. Latih satu model pendekatan lain (mis. DeBERTa-v3-large atau RoBERTa-large) pada satu fold saja, bandingkan validation score dengan ModernBERT-large. Jika lebih baik secara konsisten, baru dipertimbangkan untuk diganti pada semua fold.

## Validasi & Kriteria Keputusan

| Tahap | Kriteria Sukses | Tindakan Selanjutnya |
|---|---|---|
| Checkpoint + CV | Validation score stabil antar fold (selisih < 0.02) | Lanjut ke blending |
| Blend | Skor blend > skor model tunggal secara konsisten | Submit ke public leaderboard |
| Model alternatif | Model lain +0.01+ di validation vs baseline | Pertimbangkan pergantian model |
| Pergantian model | Setelah semua di atas dilakukan dan stagnan | Ganti ke model dengan bukti lebih baik |

## Rollback / Aman
- Simpan notebook dan model hasil training sebelumnya sebagai cadangan sebelum perubahan besar.
- Jangan submit lebih dari satu kali per hari kecuali sudah yakin ada improvement (hindari buang submission slot).
- Simpan output prediksi test dari setiap eksperimen untuk dibandingkan nanti.

## Pertanyaan Terbuka (perlu konfirmasi dari Anda)
1. Metrik kompetisi yang digunakan: apakah log loss (semakin rendah semakin baik) atau accuracy/F1 (semakin tinggi semakin baik)? Skor 0.425 merujuk pada metrik apa?
2. Apakah Anda memiliki akses untuk melihat source code notebook terakhir Anda (agar checkpoint/CV dapat ditambahkan secara tepat)?
3. Apakah Anda terbuka untuk mencoba model alternatif (DeBERTa/RoBERTa/E5) jika ModernBERT stagnan setelah perbaikan pipeline?

## File Plan
- Path: /workspace/app/.kilo/plans/name-that-llm-improvement-plan.md