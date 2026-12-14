# Tabular Foundation Models: Geleneksel Makine Öğrenmesi Yöntemleriyle Karşılaştırma


Süleyman Demirel Üniversitesi, Data Science (Yüksek Lisans), bireysel dönem ödevi.
<br>Öğrenci: İrem Şevval Kaya. 
<br>Ders sorumlusu: Prof. Dr. Ecir Uğur Küçüksille.

Bu depo, TabPFN-2, TabPFN-3.5 ve TabICLv2 tablo foundation modellerini Logistic Regression ve CatBoost ile üç açık ikili sınıflandırma veri kümesinde karşılaştıran deneylerin kodunu ve ham sonuçlarını içerir. Amaç bir "kazanan" model bulmak değil, hangi koşullarda avantaj veya sınırlılık görüldüğünü aynı protokolle ölçmektir. Üç tekrardan istatistiksel kesin üstünlük çıkarılmamıştır.

## Araştırma soruları

- **RQ1.** Foundation modeller, ROC-AUC, F1 ve balanced accuracy açısından CatBoost ve Logistic Regression'a göre nasıl bir performans sunuyor?
- **RQ2.** Eğitim örneklemi büyüdükçe ve test girdisine eksiklik eklendikçe göreli performans nasıl değişiyor?
- **RQ3.** Tahmin süreleri ve model davranışının açıklanabilirliği arasında hangi ödünleşimler ortaya çıkıyor?

## Depo içeriği

```
.
├── README.md
├── requirements.txt
├── Tabular_Foundation_Models.ipynb   # deneylerin yapıldığı Colab defteri (çıktılarıyla)
└── results/                          # ham sonuçlar (CSV), tablolar ve şekiller
```

## Not defteri hakkında

`Tabular_Foundation_Models.ipynb`, tüm deneylerin yapıldığı Colab defteridir; hücreler çalıştırıldıkları sırayla ve çıktılarıyla birlikte saklanmıştır. Çalışma sırasında bazı hücrelerin ilk sürümleri sonradan nihai sürümleriyle yeniden çalıştırılmıştır; bu yüzden aynı deney defterde birden fazla kez geçer ve **rapordaki sonuçlar yalnızca nihai hücrelerden alınmıştır** (tabloda kalın yazılmıştır). 19, 20 ve 21. hücreler yeni bir Colab oturumunda çalıştırıldığı için Drive bağlantısı orada tekrarlanır.

**Defterde iki çalıştırmanın çıktıları bir arada bulunur:**

- **Ana koşu:** tüm deneyler ve rapordaki sonuçlar. Sürümler: tabpfn 10.2.0, tabicl 2.2.0, openml 0.15.1.
- **Tekrar üretim koşusu:** 1-15. hücreler yeni bir Colab oturumunda yeniden çalıştırılmıştır. Kurulum hücresi sürümsüz olduğu için `pip` daha yeni sürümleri kurmuştur: tabpfn 10.3.0, tabicl 2.2.1, openml 0.15.2 (diğer sürümler değişmemiştir). Defterdeki 1-15. hücrelerin çıktıları (2. ve 11. hücredeki sürüm listeleri dahil) bu koşudan gelir; 16-21. hücrelerin çıktıları ana koşudan kalmıştır.

Tekrar koşuda, çıktısı defterde görünen sonuçların (Blood Transfusion baseline, foundation modeller, eksik veri deneyi, CatBoost doldurma ayrıştırması) ROC-AUC, macro F1 ve balanced accuracy değerleri yazdırılan basamaklara kadar ana koşuyla aynı çıkmıştır; yalnızca süre ölçümleri değişmiştir. Rapordaki sonuçlar ana koşuya aittir.

| Hücre | İçerik | Ürettiği dosyalar (`results/`) |
|---|---|---|
| 1 | Paket kurulumu (sürümsüz) | — |
| 2 | Yazılım sürümleri (`pip freeze`) | — |
| 3 | Drive bağlantısı, GPU kontrolü | — |
| 4 | İlk deneme: German Credit + Logistic Regression, tek bölme (sonuçlara dahil değil) | — |
| 5 | Ortak fonksiyonlar (veri yükleme, metrikler, Logistic Regression, CatBoost, çalıştırıcılar) | — |
| 6 | Blood Transfusion baseline (ilk çalıştırma) | ara dosya, 9'da yenilenir |
| 7 | Bank Marketing veri incelemesi (V12 = `duration` doğrulaması) | — |
| 8 | PR-AUC'li metrik ve Bank Marketing baseline (ara sürüm) | ara dosya, 9'da yenilenir |
| **9** | **Karışıklık matrisli metrik ve üç veri kümesinin baseline sonuçları (nihai)** | `credit-g_baseline.csv`, `blood-transfusion-service-center_baseline.csv`, `bank_marketing_baseline.csv` |
| 10 | Tablo 1 | `table1_dataset_info.csv` |
| 11 | Ortam kaydı (sürümler, GPU, RAM) | — |
| 12 | Foundation modeller, credit-g ve Blood Transfusion (ilk çalıştırma, ısınma turu yok) | ara dosya, 13'te yenilenir |
| **13** | **Isınma turu ve foundation modeller, üç veri kümesi (nihai)** | `credit-g_foundation.csv`, `blood-transfusion-service-center_foundation.csv`, `bank-marketing_foundation.csv` |
| **14** | **Test girdisinde eksik veri deneyi** | `*_missing_mcar.csv` |
| **15** | **CatBoost doldurma ayrıştırması** | `*_cb_ablation.csv` |
| **16** | **Permütasyon önemi (credit-g)** | `credit-g_perm_importance.csv` |
| **17** | **Model performans tablosu ve ham sonuçların birleştirilmesi** | `table2_performance.csv`, `all_main_results_raw.csv` |
| **18** | **Şekil 1-3 ve bölme doğrulaması** | `fig1_sample_size.png`, `fig2_missing_loss.png`, `fig3_perm_importance.png`, `fig2_data_missing.csv` |
| **19** | **Hesaplama maliyeti tablosu** | `table6_cost.csv` |
| 20 | `requirements.txt` yazımı | — |
| **21** | **Karışıklık matrisi tablosu** | `table7_confusion.csv` |

Rapordaki tablo numaraları: Tablo 1 = `table1_dataset_info.csv`, Tablo 3 = `table2_performance.csv`, Tablo 6 = `table6_cost.csv`, Tablo A1 = `table7_confusion.csv`. Bank Marketing baseline dosyası çalışma sırasında alt çizgili adla (`bank_marketing_baseline.csv`) kaydedilmiştir; analiz kodu bu adı kullanır.

## Veri kümeleri

Hepsi OpenML'den kod içinde doğrudan indirilir; elle indirmek gerekmez.

| Veri kümesi | OpenML ID | Not |
|---|---|---|
| German Credit (credit-g) | 31 | 1.000 örnek, 20 özellik |
| Blood Transfusion | 1464 | 748 örnek, 4 özellik |
| Bank Marketing | 1461 | 45.211 örnek; `duration` (OpenML'de V12) çıkarılır (arama öncesi tahmin senaryosu) |

Hedef değişken tüm modellerde alfabetik sıraya göre kodlanır: credit-g'de bad = 0, good = 1; diğer ikisinde '1' = 0, '2' = 1.

## Modeller

| Model | Kurulum |
|---|---|
| Logistic Regression | Eğitimde öğrenilen medyan/mod doldurma, standartlaştırma, one-hot; varsayılan C, `max_iter=2000` |
| CatBoost | 300 iterasyon; derinlik {4, 6, 8}, öğrenme oranı {0,03; 0,05; 0,1}, `l2_leaf_reg` {1, 3, 10} uzayından rastgele 6 yapılandırma; yalnızca eğitim bölümünde 3 katlı stratified CV (ROC-AUC) ile seçilir ve tüm eğitim verisiyle yeniden eğitilir |
| TabPFN-2 | Paket varsayılan checkpoint'i (`ModelVersion.V2`), varsayılan ayarlar |
| TabPFN-3.5 | `ModelVersion.V3_5`, varsayılan ayarlar |
| TabICLv2 | `tabicl-classifier-v2-20260212.ckpt`, varsayılan ayarlar |

Foundation modellere kategorik sütunlar metin, eksik değerler gerçek NaN olarak verilir; ölçekleme ve one-hot kodlama uygulanmaz.

## Deney protokolü

- Her veri kümesinde stratified %80 eğitim / %20 test bölmesi; tohumlar **0, 1, 2**. Tüm modeller aynı bölmeyi kullanır: foundation modellerin kullandığı test bölmesi, test indekslerinin özet değeriyle yeniden hesaplanıp doğrulanır (18. hücre); Logistic Regression ve CatBoost aynı `train_test_split` çağrısını (aynı parametreler ve tohum) kullanır.
- Test verisi hiçbir modelin ayarında kullanılmaz; tüm ön işleme eğitim bölümünde öğrenilir.
- Bank Marketing: eğitim bölümünden sınıf oranını koruyan 1.000 / 3.000 / 5.000 örneklik alt kümeler; test bölümü sabit.
- Eksik veri deneyi (senaryo A): temiz eğitimle eğitilen modeller, test tablosunun hücrelerinin %0, %10 ve %20'si rastgele silinmiş hâline uygulanır. Maske modelden bağımsızdır; tohum `1000 * seed + round(oran * 100)` ile üretilir ve tüm modeller aynı bozulmuş tabloyu alır. Bank Marketing'de yalnızca n = 5.000 kullanılır.
- Açıklanabilirlik: credit-g üzerinde her özellik için 5 tekrarlı permütasyon önemi (ROC-AUC düşüşü) ve Spearman uyumu. SHAP uygulanmamıştır.
- Ölçütler: ROC-AUC (birincil), PR-AUC, macro F1, balanced accuracy, karışıklık matrisi (0,5 eşiği). Üç tohum üzerinden ortalama ± standart sapma.

> Sütun bazlı özellik kayması (özelliklerin tamamen eksik bırakıldığı senaryo) bu sürümde çalıştırılmamıştır; ayrıntı raporun Sınırlılıklar bölümündedir.

## Yeniden çalıştırma

Deneyler Google Colab'da, Tesla T4 GPU ile çalıştırılmıştır (Python 3.13, Linux, 12 GiB RAM).

1. Yukarıdaki **Open In Colab** rozetiyle (ya da dosyayı Colab'a yükleyerek) defteri açın ve **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
2. **Paketleri sabit sürümlerle kurun.** Defterdeki 1. hücre paketleri sürümsüz kurar; daha yeni sürümler farklı sonuç verebilir. Bu hücre yerine şunu çalıştırın:
   ```
   !pip install -q tabpfn==10.2.0 tabicl==2.2.0 catboost==1.2.10 openml==0.15.1 matplotlib scipy
   ```
3. **Orijinal sonuçları koruyun.** Defter, sonuçları Google Drive'da `MyDrive/tabular_odev/results` klasörüne yazar ve aynı adlı dosyaların üzerine yazar. Yeniden çalıştırmadan önce Drive'daki `results` klasörünün adını `results_orijinal` yapın; defter yeni bir `results` klasörü oluşturur.
4. TabPFN-3.5 için (isteğe bağlı):
   - [ux.priorlabs.ai](https://ux.priorlabs.ai) adresinde hesap açıp lisansı kabul edin ve bir erişim anahtarı alın.
   - Colab'da **Secrets (anahtar simgesi)** bölümüne `TABPFN_TOKEN` adıyla ekleyin ve bu deftere erişim izni verin.
   - Anahtarı hiçbir hücreye veya dosyaya yazmayın.
   - Anahtar yoksa TabPFN-3.5 koşuları `[HATA]` verip atlanır; TabPFN-2 ve TabICLv2 çalışmaya devam eder.
5. Hücreleri sırayla çalıştırın. 4, 6, 7 ve 8. hücrelerin yaptığı işler nihai hâlleriyle 9. hücrede yeniden yapıldığı için bu dört hücre atlanabilir; atlamazsanız aynı deneyler tekrarlanır ve toplam süre uzar. **12. hücre atlanmamalıdır:** foundation model tanımlarını (`FM_MODELS`, `run_fm`) içerir ve 13. hücre bunlara bağlıdır.
   Colab oturumu kapanırsa 1 (ya da yukarıdaki kurulum komutu), 3 ve 5. hücreleri yeniden çalıştırın. 14. hücreden itibaren deneyler doğrudan devam eder (14. hücre foundation model tanımlarını kendisi yapar); 13. hücreden devam edecekseniz önce 12. hücreyi çalıştırın. Her deney sonuçlarını kendi CSV dosyasına yazar.
6. Sonuçları karşılaştırmak için defterin sonuna şu hücreyi ekleyebilirsiniz:
   ```python
   a = pd.read_csv("/content/drive/MyDrive/tabular_odev/results_orijinal/all_main_results_raw.csv")
   b = pd.read_csv("/content/drive/MyDrive/tabular_odev/results/all_main_results_raw.csv")
   key = ["dataset", "model", "n_train", "seed"]
   m = a.merge(b, on=key, suffixes=("_orijinal", "_yeni"))
   m["fark_roc_auc"] = (m.roc_auc_orijinal - m.roc_auc_yeni).abs()
   print(len(a), len(b), len(m))
   print(m.groupby(["dataset", "model"])["fark_roc_auc"].max().round(4))
   ```

Çalışma süresi ölçülmemiştir. Foundation modellerin ilk çağrısında model dosyaları indirileceği için ilk koşu daha uzun sürer; süre ölçümleri ısınma turundan sonra alınmıştır.

**Tekrar üretim testi:** 1-15. hücreler yeni bir Colab oturumunda, daha yeni paket sürümleriyle yeniden çalıştırılmıştır (ayrıntı yukarıda, "Not defteri hakkında"). 16-21. hücreler (permütasyon önemi, tablolar, şekiller) yeniden çalıştırılmamıştır. [tarih]

## Kullanılan sürümler

| Bileşen | Ana koşu | Tekrar koşu |
|---|---|---|
| Python | 3.13.16 | 3.13.16 |
| tabpfn | 10.2.0 | 10.3.0 |
| tabicl | 2.2.0 | 2.2.1 |
| catboost | 1.2.10 | 1.2.10 |
| scikit-learn | 1.6.1 | 1.6.1 |
| torch | 2.11.0+cu130 | 2.11.0+cu130 |
| pandas / numpy | 2.2.3 / 2.1.3 | 2.2.3 / 2.1.3 |
| openml | 0.15.1 | 0.15.2 |
| GPU | Tesla T4 (15.360 MiB) | Tesla T4 (15.360 MiB) |

`requirements.txt` ana koşunun sürümlerini sabitler; `matplotlib` ve `scipy` sürümleri deney oturumunda kaydedilmediği için sürümsüzdür. Colab'daki torch sürümü ortamın CUDA yapısına bağlıdır; yukarıdaki kurulum komutu yalnızca `tabpfn`, `tabicl`, `catboost` ve `openml` paketlerini sabitler, diğerlerinin sürümleri Colab ortamından gelir ve 11. hücrede yazdırılır.

## Tekrarlanabilirlik notları

- Tüm bölmeler, alt kümeler ve maskeler 0, 1, 2 tohumlarına bağlıdır. CatBoost, TabPFN ve TabICLv2 de bu tohumlarla başlatılır.
- GPU hesaplamaları nedeniyle aynı kodun tekrar çalıştırılmasında son basamaklarda küçük farklar çıkabilir.
- Yazılım sürümleri değişirse (özellikle `tabpfn` ve `tabicl` varsayılan modelleri) sonuçlar değişebilir; ancak tabpfn 10.3.0 ve tabicl 2.2.1 ile yapılan tekrar koşuda defterde görünen sonuçlar değişmemiştir.
- TabPFN-2 için kullanılan checkpoint paketin varsayılanıdır ve dosya adında "finetuned" geçer. Nature makalesindeki ağırlıklarla birebir aynı olduğu doğrulanmamıştır.
- TabPFN-3.5 ağırlıkları ticari olmayan lisanslıdır; bu çalışma akademik amaçlıdır.

## Lisans ve kaynaklar

- Veri kümeleri OpenML üzerinden, kendi lisans koşullarıyla kullanılmıştır.
- Model paketleri: [tabpfn](https://pypi.org/project/tabpfn/), [tabicl](https://github.com/soda-inria/tabicl).
- Tam kaynakça raporda yer alır.

## Üretken yapay zekâ kullanımı

Kod geliştirme, deney tasarımı, literatür kaynaklarının taranması ve rapor taslağı hazırlama aşamalarında Claude (Anthropic) kullanılmıştır. Deneyler öğrenci tarafından Colab'da çalıştırılmıştır.
