# Plan: Tingkatkan Skor Kompetisi Kaggle "Name That LLM" (Final, siap implementasi)

## Konteks
- Kompetisi: Name That LLM (multi-class text classification: teks -> LLM pembuat, 18 kelas)
- Skor terbaik saat ini: 0.425 (notebook: `name-that-llm-modernbert-large-tf-idf-blend-ald`)
- Model baseline: ModernBERT-large + TF-IDF + LogisticRegression blend
- Data: train 2699 baris, test 3 baris, 18 labels, GroupKFold by `prompt_id`
- Lingkungan: Kaggle GPU T4 x2, Internet OFF, < 9h, model dari `/kaggle/input/models/.../modernbert-large`

## Analisis masalah (berdasarkan kode notebook aktual)
Masalah bukan pilihan model, melainkan pipeline training:

1. **Overfit parah** — Loss training turun ke `0.0000` pada epoch 5-8 di semua 5 fold. Model menghafati training data. Inference menggunakan model dari **epoch terakhir** (overfit), bukan checkpoint terbaik.
2. **Tidak ada checkpoint** — Tidak ada `torch.save` sama sekali. Model dihapus (`del model`) setelah setiap fold. Tidak ada pemilihan model berdasarkan validation score.
3. **Scheduler dipanggil sebelum `optimizer.step()`** — Warning PyTerima: `sch.step()` sebelum `opt.step()`, learning rate schedule terlewat satu nilai.
4. **Hanya 1 seed** (`SEEDS = (42,)`) — kurang stabil.
5. **Tidak ada early stopping** — Training paksa 8 epoch penuh meski validation mungkin sudah tidak membaik sejak epoch 3-4.

## Keputusan Arsitektur
**Tetap lanjutkan dengan ModernBERT-large + TF-IDF sebagai baseline.** Jangan perganti model sepenuhnya saat ini karena:
1. Tidak ada bukti bahwa arsitektur adalah botleneck — masalah utama adalah overfit + tidaknya checkpoint.
2. Pergantian model memerlukan retraining dari nol dan menghabiskan submission slot tanpa jaminan improvement.
3. Blend transformer + TF-IDF adalah pendekatan valid untuk kompetisi ini.

Kriteria pergantian model (hanya setelah semua tindakan di bawah diterapkan dan skor stagnan 2–3 putaran submit):
- Coba DeBERTa-v3-large / RoBERTa-large / E5-large sebagai encoder pengganti ModernBERT
- Bandingkan dengan validation konsisten (k-fold) sebelum submit

## Tindakan Prioritas Tinggi (segera dilakukan)

### 1. Evaluasi per epoch + simpan checkpoint terbaik
Di dalam loop training per fold, setelah setiap epoch:
- Evaluasi model pada validation set (hitung validation loss dan/atau balanced accuracy)
- Simpan `model.state_dict()` ke `/kaggle/working/checkpoint_best_fold{fold}.pt` jika validation score terbaik
- Saat inference di akhir fold, muat checkpoint terbaik, bukan model dari epoch terakhir
- Hapus model dari GPU setelah selesai untuk mengosongkan memori

### 2. Early stopping
- Jika validation loss tidak membaik selama N epoch berturut-turut (patience=2), hentikan training awal untuk fold tersebut
- Hindari overfit lebih lanjut

### 3. Perbaiki urutan optimizer & scheduler
Urutkan menjadi:
```python
scaler.step(opt)
scaler.update()
sch.step()     # sch.step() SETELAH opt.step()
opt.zero_grad()
```

### 4. Tambah lebih banyak seed
- Ubah `SEEDS = (42,)` menjadi `SEEDS = (42, 123, 2024)` misalnya, atau minimal 3 seed
- Rata-rati prediksi OOF dan test dari semua seed untuk stabilitas

### 5. Pertahankan k-fold 5 × GroupKFold by `prompt_id`
- Sudah benar. Pertahankan.
- Pastikan setiap fold memiliki model checkpoint tersendiri

### 6. Blend weight tuning (sudah ada, pertahankan)
- Blend weight dipilih berdasarkan OOF balanced accuracy (sudah benar, jangan pakai test/public leaderboard)
- Pertahankan rentang `BLEND_WEIGHTS = np.round(np.arange(0.0, 1.01, 0.1), 2)` atau perhalus ke 0.05 di sekitar terbaik

## Estimasi efek perubahan
- Checkpoint terbaik + early stopping: mencegah inference menggunakan model overfit (epoch 8). Harapan improvement signifikan karena loss validation kemungkinan sudah naik sejak epoch 4-5.
- Perbaikan urutan scheduler: learning rate schedule yang benar, stabilitas training lebih baik.
- Multi-seed: OOF dan test prediction lebih stabil, mengurangi variansi.

## Validasi & Kriteria Keputusan

| Tahap | Kriteria Sukses | Tindakan Selanjutnya |
|---|---|---|
| Checkpoint + early stopping | Validation loss balanced antar fold, tidak ada overfit ke 0.0000 | Lanjut ke multi-seed + blend |
| Multi-seed | OOF balanced accuracy stabil (selisih antar seed < 0.01) | Submit ke public leaderboard |
| Model alternatif | Model lain +0.01+ di validation vs baseline | Pertimbangkan pergantian model |
| Pergantian model | Setelah semua di atas dilakukan dan stagnan | Ganti ke model dengan bukti lebih baik |

## Rollback / Aman
- Simpan notebook asli sebagai cadangan sebelum perubahan besar.
- Simpan checkpoint terbaik di `/kaggle/working/` (tidak hilang dalam sesi yang sama).
- Jangan submit lebih dari sekali per hari kecuali sudah yakin ada improvement (hindari buang submission slot).
- Simpan output prediksi test dari setiap eksperimen untuk dibandingkan nanti.

## Pertanyaan Terbuka (perlu konfirmasi dari Anda)
1. Metrik kompetisi yang digunakan: apakah balanced accuracy, log loss, atau accuracy? Skor 0.425 merujuk pada metrik apa? (Kode Anda menggunakan `balanced_accuracy_score` untuk OOF selection.)
2. Apakah Anda ingin saya memberikan patch kode konkret (diff) untuk cell training di notebook Anda, atau cukup rencana ini?

## File Plan
- Path: /workspace/app/.kilo/plans/name-that-llm-improvement-plan.md