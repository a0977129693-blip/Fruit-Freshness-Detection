# 第九組｜水果新鮮度辨識
數位影像處理與應用期末專題。網頁將同一張照片交給 YOLOv8n 與 MLP，各自顯示原圖及調整後的六類結果。只有 YOLO 提供偵測框，兩者分數不能直接比較。

## 資料與權重
本庫提供程式碼、筆記本及統計表。完整實驗需要另取配套資料。請從期末報告附錄 C 的「影像資料集與標註檔」連結下載 第九組_雙模型重現資料.zip，其中含資料快取、弱標註、訓練紀錄、模型和相同版本程式。解壓後進入 02_完整程式專案 即可使用，或將其中 data、diagnostics、external、pretrained、results、yolo_data、yolo_runs 七個資料夾合併到本庫根目錄。
- [原始水果資料集](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)；切分見 data/manifest.json，框見 yolo_data/labels。原始照片不等同於重現用的固定切分。
- 網路實拍來源與授權見 external/sources.json，合照來自 [OpenCV](https://github.com/opencv/opencv/blob/4.x/samples/data/fruits.jpg)。資料與權重請依各來源授權使用。
- 部署權重為 results/yolo/deployed.pt 及 results/MLP_both_42.npz。兩者皆使用 seed 42。

## Windows 本機執行
請使用 Python 3.11，在含 app.py 的資料夾開啟 PowerShell，依序執行

```powershell
py -3.11 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-yolo.txt
.venv/Scripts/python.exe app.py
```

開啟 http://127.0.0.1:8765/ ，選擇範例或上傳照片，按「辨識並比較」。改動亮度、模糊後需重新辨識。CSV 的 original、changed 分別代表原圖與調整後。MLP 使用全圖特徵，未使用 YOLO 框。

## 重現
將 第九組_雙模型實驗.ipynb 上傳至 Colab，執行所有儲存格，提示時選取未解壓的重現資料 ZIP。預設以逐張預測重算指標並執行一張雙模型推論。
在本機虛擬環境亦可執行 python tools/chapter4.py、python tools/demo_dual.py。前者產生 results/chapter4 圖表與統計，後者比較兩個模型。完整重跑及重訓選項見筆記本。資料採固定來源分組，三個訓練種子不等同五折驗證。弱標註框及 16 張網路實拍的限制見期末報告。
