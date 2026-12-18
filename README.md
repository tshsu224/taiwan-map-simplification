# 臺灣鄉鎮市區界線地圖的向量繪製與路徑簡化

**Vector Rendering and Path Simplification of Taiwan's Administrative Boundary Map**
多媒體系統期末專案

> 完整的方法推導、所有數據表與討論在 [`report.md`](report.md)。
> 想知道**這件事為什麼重要**、**和多媒體系統課程有什麼關聯**，請看 [`OVERVIEW.md`](OVERVIEW.md)。

![人口密度分層設色圖（原始資料）](output/maps/choropleth_original.png)

---

## 1. 專案在做什麼

數位地圖用「向量路徑」（一串座標點）儲存行政區的邊界。內政部公開的全臺 368 個鄉鎮市區界線非常精細：

- **1,147,634 個頂點**、GeoJSON 檔案 **26.5 MB**
- 但在一般螢幕上畫整個臺灣時，一個像素約等於 400 公尺，絕大部分細節根本小於一個像素，畫了也看不到。

所以這個專案要回答兩個問題：

1. **邊界可以簡化到什麼程度，畫出來才會被看出差別？**
   簡化可以讓檔案變小、繪製變快，但簡化太多地圖會變形。要找出「看不出差別又最省」的那個點。
2. **簡化會在相鄰區域之間造成什麼問題？要怎麼避免？**
   兩個相鄰鄉鎮共用一條邊界。如果每個鄉鎮各自簡化，同一條邊界會被簡化成兩種不同的樣子，中間就會出現**空隙**與**重疊**。

為了能精準比較，**地圖繪圖器與簡化演算法都是我們自己寫的**，沒有用 GIS 或繪圖函式庫：

| 自己實作 | 說明 |
|---|---|
| 向量繪圖器 | 掃描線填色（non-zero winding 規則）+ 4×4 supersampling 反鋸齒 |
| 簡化演算法 | Douglas-Peucker（DP），並做「各區獨立簡化」與「共用邊界簡化」兩種版本 |
| 地圖投影 | TWD97 TM2 橫麥卡托投影（經緯度 → 公尺） |
| 評估指標 | 像素誤差、IoU、空隙 / 重疊面積 |

第三方套件只用在：`numpy`（陣列運算）、`Pillow`（存 PNG、畫中文字）、`matplotlib`（畫數據折線圖，不是畫地圖）、`pyshp`（讀政府的 SHP 檔）。

---

## 2. 一分鐘看懂結論

| 問題 | 答案 |
|---|---|
| 建議容許誤差（1080p 全臺地圖） | **20 m** |
| 20 m 時頂點剩多少 | 1,147,634 → **92,025**（剩 8.0%） |
| 檔案大小 | 26.5 MB → **2.19 MB**（gzip 後 0.63 MB） |
| 繪製時間 | 1.97 s → **0.47 s**（約快 4.2 倍） |
| 畫面變化 | 只有 **0.28%** 的陸地像素有可察覺的變化，平均 IoU **0.995** |
| 各區獨立簡化（20 m） | 產生約 **4.8 km² 空隙 + 4.8 km² 重疊** |
| 共用邊界簡化（20 m） | 空隙 **0**、重疊 **0** |
| 經驗法則 | **容許誤差 ≈ 每像素代表公尺數的 1/20**（常見的「半個像素」規則在這張地圖上太寬鬆） |

---

## 3. 怎麼做（流程）

```
 政府開放資料                      前處理                          簡化                         繪圖 & 評估
┌──────────────────┐      ┌────────────────────┐      ┌─────────────────────────┐      ┌────────────────────────┐
│ 鄉鎮市區界線 SHP │─────▶│ SHP → GeoJSON      │      │ A. 各區獨立 DP          │      │ 自寫繪圖器畫分層設色圖 │
│ (國土測繪中心)   │      │ 投影成 TWD97 TM2(m)│─────▶│ B. 共用邊界 DP          │─────▶│ 與原圖比較：           │
│ 村里人口 ODRP014 │─────▶│ 村里人口加總到鄉鎮 │      │    (拆成 arc，每條只    │      │  像素誤差 / IoU /      │
│ (戶政司)         │      │ 計算面積、人口密度 │      │     簡化一次)           │      │  空隙重疊 / 檔案大小 / │
└──────────────────┘      └────────────────────┘      │ ε = 0,1,2,5…2000 m      │      │  繪製時間              │
                           prepare_data.py             └─────────────────────────┘      └────────────────────────┘
                                                        simplify.py                      renderer.py / metrics.py
```

### 3.1 資料前處理（`src/prepare_data.py`、`src/geometry.py`）

| 資料 | 來源 | 處理 |
|---|---|---|
| 鄉(鎮、市、區)界線 1140318 | 內政部國土測繪中心（政府資料開放平臺 dataset 7441） | SHP 轉 GeoJSON，368 區、1,147,634 個頂點、1,036 個環 |
| 村里戶數、單一年齡人口 ODRP014（2025 年 10 月） | 內政部戶政司開放資料 API | 7,750 個村里依代碼前 8 碼加總成鄉鎮，合計 23,310,853 人 |
| 面積 | 自己算 | 投影成公尺座標後用鞋帶公式計算，人口密度 = 人口 ÷ 面積 |

另外兩個關鍵步驟：
- **全域頂點表**：座標完全相同的點給同一個 id。原本 114 萬個頂點其實只有 64 萬個不同點，代表相鄰鄉鎮的共用邊界在資料中是逐點一致的，這是「共用邊界簡化」的前提。
- **統一環的方向**：外環逆時針、洞順時針，讓 non-zero 填色規則能正確把洞留空。

### 3.2 向量繪圖器（`src/renderer.py`）

1. 把多邊形的每條邊和「子掃描線」求交點。
2. 交點依 (y, x) 排序，沿著累加每條邊的方向（+1 / −1）得到 winding 數；**winding ≠ 0 就是內部**（non-zero 規則）。
3. 每個像素用 4×4 = 16 個取樣點，覆蓋率 = 內部取樣點數 / 16 → 邊緣平滑（反鋸齒）。
4. 全程用 numpy 向量化，不逐像素跑 Python 迴圈。

因為共用的邊在計算前會先統一方向，兩個相鄰鄉鎮在共用邊上的覆蓋率剛好互補，所以**繪圖器本身不會產生縫隙**——後面看到的縫都是簡化造成的真實幾何縫。

### 3.3 Douglas-Peucker 簡化（`src/simplify.py`）

DP 的概念：找出離「首尾連線」最遠的點，距離大於容許誤差 ε 就保留並從那裡切成兩段繼續處理，否則刪掉中間所有點。容許誤差用**公尺**表示（因為座標已投影成公尺）。

兩種策略：

| | A. 各區獨立簡化 | B. 共用邊界簡化（類似 TopoJSON） |
|---|---|---|
| 做法 | 每個鄉鎮的每個環各自做 DP | 先找出三區交界等「交會點」，把邊界切成 1,737 條 arc（965 條兩區共用、772 條是海岸線），**每條 arc 只簡化一次**，再組回各鄉鎮 |
| 問題 | 同一條邊界被簡化兩次、保留的點不同 → 空隙與重疊 | 鄰區永遠用同一條簡化後的線 → 不會有空隙 |

### 3.4 評估指標（`src/metrics.py`）

| 指標 | 意義 |
|---|---|
| 頂點數 / 檔案大小 | 簡化省了多少（GeoJSON 與 gzip） |
| 繪製時間 | 自寫繪圖器畫一張 1080p 地圖的時間（3 次取中位數） |
| 像素誤差 | 在 720 / 1080 / 1440 / 2160p 下和原圖逐像素比較，任一顏色通道差 ≥ 32/255 就算「看得出變化」，以佔陸地像素的 % 表示 |
| IoU | 每個鄉鎮簡化前後形狀的「交集 / 聯集」，1 = 完全一樣 |
| 空隙 / 重疊 | 在 40 m 網格上把所有鄉鎮覆蓋率加總，<1 的內陸區域是空隙，>1 是重疊（km²） |

測試的容許誤差：**0、1、2、5、10、20、50、100、200、500、1000、2000 公尺**。

---

## 4. 產出了什麼（結果圖）

### 4.1 人口密度分層設色圖

用未簡化資料、完全由自寫繪圖器畫出（最上方那張）。包含主圖（臺灣本島、澎湖等）與連江縣、金門縣插圖；縣市界與海岸線畫得較粗。密度最高是新北市永和區（34,349 人/km²），最低是高雄市桃源區（4.25 人/km²），差約 8,000 倍，所以用接近對數間距的 8 級色階。

建議的 20 m 簡化版本（`output/maps/choropleth_recommended.png`），肉眼幾乎看不出和原圖的差別：

![20 m 簡化版](output/maps/choropleth_recommended.png)

### 4.2 不同簡化程度並排

![不同容許誤差並排](output/maps/compare_levels.png)

全臺尺度下 100 m（剩 2.5% 頂點）和原圖幾乎分不出來；500 m 海岸線開始出現折角；2000 m 鄉鎮已明顯變成多邊形，離島縮成三角形或消失。

### 4.3 放大圖（澎湖、金門、馬祖、東北角）

![放大比較](output/maps/zoom_levels.png)

20 m 與原圖相同；100 m 小海灣被拉直；500 m 許多小島被壓成細三角形或整個消失（DP 只看距離、不看面積，寬度小於 ε 的小島會被刪掉）。

### 4.4 頂點數、檔案大小、繪製時間

![大小與速度](output/charts/size_and_speed.png)

- 頂點數隨容許誤差近似冪次下降；1 m 就能刪掉 54% 的頂點（多半是幾乎共線的點）。
- 檔案大小與頂點數成正比。
- 繪製時間在 20 m 之後就幾乎不再下降——瓶頸已變成「填像素」，再簡化只是犧牲準確度。

### 4.5 準確度（像素誤差與 IoU）

![準確度](output/charts/accuracy.png)

20 m 時平均 IoU 0.995；最差的都是離島鄉鎮（面積小、相對誤差大）。1000 m 起有鄉鎮整個消失（IoU = 0）。

### 4.6 各區獨立 vs 共用邊界：空隙與重疊

![空隙與重疊數據](output/charts/gaps_overlaps.png)

![臺中市中心放大：獨立簡化（左）vs 共用邊界（右），上排 100 m、下排 500 m](output/maps/gaps_independent_vs_shared.png)

- **各區獨立簡化**：只要 ε > 0 就有空隙與重疊，且兩者面積幾乎相等（同一條線的兩份副本往不同方向偏）。20 m 約 4.8 km²，200 m 約 91 km²。上圖左側的紅色是重疊、藍色是空隙。
- **共用邊界簡化**：所有容許誤差下空隙都是 0；重疊在 100 m 以下趨近 0，≥ 200 m 時因為不同 arc 被拉直後互相交叉，出現少量重疊（最多 1.1 km²）。

### 4.7 主要數據（共用邊界法）

| 容許誤差 (m) | 頂點數 | GeoJSON MB | 繪製時間 s | 1080p 變動像素 % | 平均 IoU | 空隙 km² 獨立 → 共用 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,147,634 | 26.48 | 1.97 | 0.000 | 1.0000 | 0.003 → 0.003 |
| 5 | 215,747 | 5.05 | 0.68 | 0.049 | 0.9989 | 0.944 → 0.003 |
| **20** | **92,025** | **2.19** | **0.47** | **0.281** | **0.9954** | **4.790 → 0.002** |
| 100 | 29,131 | 0.74 | 0.36 | 2.201 | 0.9782 | 35.599 → 0.000 |
| 500 | 7,249 | 0.23 | 0.32 | 9.032 | 0.9081 | 344.639 → 0.000 |
| 2000 | 2,578 | 0.13 | 0.31 | 17.836 | 0.7624 | 2044.686 → 0.000 |

完整表格見 [`output/results/tables.md`](output/results/tables.md)，原始數據見 `output/results/metrics.csv`。
（繪製時間會因電腦而異，重跑時數字可能不同，但相對趨勢一致。）

### 4.8 建議容許誤差

| 用途 | 建議 | 理由 |
|---|---|---|
| 全臺地圖，720p | **50 m** | 變動像素 0.69%，GeoJSON 1.2 MB |
| 全臺地圖，1080p–4K | **20 m** | 變動像素 0.28–0.76%，GeoJSON 2.2 MB，繪製約快 4 倍 |
| 縣市 / 城市尺度（放大 5–10 倍） | 2–5 m | 依「ε ≈ 每像素公尺數 / 20」換算 |
| 方法 | 一律用共用邊界法 | 獨立簡化在 20 m 就有約 10 km² 的空隙 + 重疊 |

網頁地圖可以預先產生幾個層級（例如 5、20、100 m），依縮放等級切換。

### 4.9 擴充實驗

在基本實驗之外，`src/run_extensions.py` 做了四組延伸實驗（細節與完整數據見 [`report.md`](report.md) 第 5 章）：

| 擴充 | 做了什麼 | 主要結果 |
|---|---|---|
| **演算法比較 + 小島保護** | 在相同頂點數下比較 Douglas-Peucker 與 Visvalingam–Whyatt（VW）；簡化後少於 4 點的環補回最重要的點 | 建議區間（5–100 m）DP 較好（20 m 時變動像素 0.28% vs 0.41%）；大幅簡化時 VW 略好但刪掉更多小島。小島保護讓消失的島降為 **0**，20 m 時只多 1.2% 頂點 |
| **座標量化 + 差分編碼 + 熵編碼** | 自訂二進位格式 TWM1（共用 arc、量化、差分、zigzag + varint），加自寫 Huffman 編碼與解碼器 | 20 m 地圖從 GeoJSON **2.19 MB → 169 KB**（原始 26.5 MB 的 0.64%）；量化步長取容許誤差的 1/4 幾乎不影響畫面 |
| **漸進式傳輸** | 依重要性分層傳送，新點用「前後已知點中點」做預測編碼 | 只收到 **64 KB（全部的 3%）** 就能顯示 SSIM 0.96 的地圖；262 KB 即達建議的 20 m 品質 |
| **反鋸齒比較 + SSIM** | 1×1、2×2、4×4、8×8 取樣和 16×16 參考圖比較；自寫 SSIM 指標 | 4×4 是畫質與速度的轉折點（誤差為無反鋸齒的 1/7，時間只多 40%） |
| **動畫與互動網頁** | 簡化過程 GIF、漸進載入 GIF、拖拉對比滑桿網頁 | 見 `output/extensions/anim/`、`output/extensions/viewer/index.html` |

![DP vs VW 與小島保護](output/extensions/charts/algorithms.png)

![編碼與漸進式傳輸](output/extensions/charts/encoding.png)

![簡化過程動畫](output/extensions/anim/simplification.gif)

---

## 5. 專案結構

```
taiwan-map-simplification/
├── README.md                 ← 本檔：專案總覽
├── OVERVIEW.md               ← 白話說明：在做什麼、為什麼重要、和多媒體系統課程的關聯
├── report.md                 ← 完整報告（方法細節、全部數據、討論、限制）
├── requirements.txt
├── src/
│   ├── prepare_data.py       ① 下載開放資料 → data/townships.geojson、data/population_density.csv
│   ├── geometry.py           TWD97 TM2 投影、GeoJSON 讀取、全域頂點表、環方向整理
│   ├── renderer.py           自寫向量繪圖器（掃描線 + non-zero winding + supersampling）
│   ├── simplify.py           Douglas-Peucker；各區獨立簡化；拓樸 arc 共用邊界簡化
│   ├── importance.py         DP / VW 頂點重要性、依門檻或頂點數挑選、小島保護
│   ├── encoding.py           量化、差分、zigzag + varint、Huffman、TWM1 二進位格式、漸進式傳輸
│   ├── mapstyle.py           分層設色、主圖 + 馬祖/金門插圖 + 圖例的版面、字型設定
│   ├── metrics.py            像素誤差、SSIM、檔案大小、IoU、空隙與重疊
│   ├── run_experiments.py    ③ 跑基本實驗並輸出地圖、圖表、表格
│   ├── run_extensions.py     ④ 跑擴充實驗（演算法、編碼、漸進式傳輸、反鋸齒、動畫、網頁）
│   ├── test_core.py          ② 單元測試（面積、洞、星形 non-zero vs even-odd、共用邊無縫、DP 正確性）
│   └── test_extensions.py    ② 擴充功能測試（重要性 = DP、VW、varint、Huffman、TWM1 與漸進式可還原、SSIM）
├── data/
│   ├── townships.geojson     368 個鄉鎮界線（原始精度，由 prepare_data.py 產生）
│   ├── population_density.csv 鄉鎮人口、面積、人口密度
│   └── raw/                  下載的原始 SHP（未上傳 GitHub，執行 prepare_data.py 會自動下載）
└── output/
    ├── maps/                 地圖（分層設色、並排比較、放大、空隙比較）
    ├── charts/               數據折線圖
    ├── results/              metrics.csv / metrics.json / tables.md
    ├── geojson/              20 m 簡化後的 GeoJSON（共用邊界版、獨立版）
    └── extensions/           擴充實驗：maps/、charts/、anim/（GIF）、viewer/（對比網頁）、results/
```

### 輸出檔對照專案要求

| 專案要求 | 檔案 |
|---|---|
| 1. 分層設色地圖 | `output/maps/choropleth_original.png`、`output/maps/choropleth_recommended.png` |
| 2. 不同簡化程度並排 + 放大圖 | `output/maps/compare_levels.png`、`output/maps/zoom_levels.png` |
| 3. 頂點數、檔案大小、繪製時間、像素誤差、IoU 對容許誤差 | `output/charts/size_and_speed.png`、`output/charts/accuracy.png` |
| 4. 獨立簡化 vs 共用邊界的空隙與重疊 | `output/charts/gaps_overlaps.png`、`output/maps/gaps_independent_vs_shared.png` |
| 5. 建議容許誤差與討論 | `report.md`、`output/results/tables.md` |
| 所有數據 | `output/results/metrics.csv`、`output/results/metrics.json` |
| 簡化後資料 | `output/geojson/`、`output/extensions/results/townships_dp20_q1m.twm` |
| 擴充實驗 | `output/extensions/`（圖表、動畫、對比網頁、`results/extensions.json`） |

---

## 6. 怎麼執行

需要 Python 3.10 以上（開發時用 3.11）。

```powershell
pip install -r requirements.txt

python src/prepare_data.py        # ① 下載政府開放資料，產生 data/ 底下的檔案（repo 已附，可略過）
python src/test_core.py           # ② 繪圖器與 DP 的單元測試
python src/test_extensions.py     # ② 擴充功能的測試（含真實資料，約 20 秒）
python src/run_experiments.py     # ③ 跑基本實驗（約 15–25 分鐘）
python src/run_experiments.py --quick          # 只跑 3 個容許誤差，快速確認程式能跑
python src/run_experiments.py --outputs-only   # 不重算，用既有 metrics.json 重新產生表格、圖表、地圖
python src/run_extensions.py      # ④ 跑擴充實驗（約 15 分鐘）
python src/run_extensions.py --only B,D        # 只跑指定段落：A 演算法、B 編碼、C 反鋸齒、D 動畫與網頁
```

- `data/townships.geojson` 與 `data/population_density.csv` 已經在 repo 裡，**clone 下來可以直接跑 ②③**。
- 中文字型使用 Windows 內建的微軟正黑體（`C:/Windows/Fonts/msjh.ttc`）。macOS / Linux 請修改 `src/mapstyle.py` 裡的 `FONT` 指向可用的中文字型（例如 Noto Sans CJK）。

---

## 7. 限制與未來工作

- 繪圖器是 Python + numpy，絕對秒數比 C / GPU 慢，但不同設定之間的相對比較仍有效。
- 小島消失的問題已用小島保護解決；但大容許誤差下不同 arc 之間仍可能交叉，可以再實作 Saalfeld 拓樸保持演算法。
- 漸進式傳輸比一次傳送多 25–54% 的總量，位置編碼還有改進空間。
- 東沙、南沙太平島、釣魚臺離主圖太遠沒有畫出（但有計入頂點數與檔案大小）。
